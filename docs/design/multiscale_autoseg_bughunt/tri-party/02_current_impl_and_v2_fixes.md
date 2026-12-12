# Current Multi-Volume Pyramid & v2 Bug-Fix Code Under Adversarial Audit

## A. `rods.rs`: Evidence Field, Per-Direction Null SD, Wrap-Safe Whitening & Tiled High-Res L1

```rust
// autoseg/rods.rs:105-225
105: /// Reusable calibrated evidence container consumed by `trace_filament_polylines`.
106: /// Can be produced by Classical v5, Neural `TmvSegNet-F`, or Hybrid Union.
107: pub struct FilamentEvidenceField {
108:     pub dims: [usize; 3],
109:     pub apix_nm: [f32; 3],
110:     /// Calibrated seed/continuation evidence score (Z-score or calibrated logit/score).
111:     pub score: Vec<f32>,
112:     /// Sharp transverse ridge field for damped sub-voxel recentering (fine DoG or centerline heatmap).
113:     pub ridge: Vec<f32>,
114:     /// Primary unit 3D tangent per voxel.
115:     pub dir1: Vec<[f32; 3]>,
116:     /// Secondary crossing unit 3D tangent per voxel (`[0.0; 3]` if absent).
117:     pub dir2: Vec<[f32; 3]>,
118:     /// 3D block-quantile whitened DoG field on the same grid for physical disjoint-block verification.
119:     pub verify_filt: Vec<f32>,
120:     /// Analytical null SD of a 24 nm direction-locked 1D line average on `verify_filt` (median).
121:     pub verify_block_sd: f32,
122:     /// Per-direction analytical 24 nm null SDs matching `build_hemisphere_dirs()` (136 entries;
123:     /// empty falls back to scalar `verify_block_sd`). Eliminates directional tilt-axis / missing-wedge
124:     /// streak inflation without penalizing non-streak biological orientations.
125:     pub verify_dir_sds: Vec<f32>,
126:     /// When true (neural or hybrid mode), continuation uses `score` primarily and `verify_filt` as gate;
127:     /// when false (classical mode), continuation uses direction-locked `verify_filt` (1-DOF zero-mean null!).
128:     pub neural_primary: bool,
129:     /// Tight exclusion mask (membranes / MTs).
130:     pub excl: Vec<bool>,
131: }
132: 
133: impl FilamentEvidenceField {
134:     /// Returns the exact directional 24 nm null SD along unit tangent `u` (taking the max over a
135:     /// `±20°` cone in the 136-direction hemisphere codebook so off-grid stationary tilt-axis streaks
136:     /// cannot sneak between codebook angles).
137:     #[inline]
138:     pub fn verify_sd_for_dir(&self, u: [f32; 3]) -> f32 {
139:         let base = self.verify_block_sd.max(0.25);
140:         if self.verify_dir_sds.len() != 136 {
141:             return base;
142:         }
143:         static DIRS: std::sync::OnceLock<Vec<[f32; 3]>> = std::sync::OnceLock::new();
144:         let dirs = DIRS.get_or_init(build_hemisphere_dirs);
145:         let ul = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
146:         if ul < 1e-4 {
147:             return base;
148:         }
149:         let inv_l = 1.0 / ul;
150:         let ux = u[0] * inv_l;
151:         let uy = u[1] * inv_l;
152:         let uz = u[2] * inv_l;
153:         let mut max_cone = 0.0f32;
154:         let mut best_dot = -1.0f32;
155:         let mut nearest = base;
156:         for (k, &d) in dirs.iter().enumerate() {
157:             let dp = (ux * d[0] + uy * d[1] + uz * d[2]).abs();
158:             if dp >= 0.94 {
159:                 max_cone = max_cone.max(self.verify_dir_sds[k]);
160:             }
161:             if dp > best_dot {
162:                 best_dot = dp;
163:                 nearest = self.verify_dir_sds[k];
164:             }
165:         }
166:         let sd = if max_cone > 0.0 { max_cone } else { nearest };
167:         sd.max(0.85 * base).max(0.25)
168:     }
169: }
170: 
171: #[derive(Clone, Copy, Debug)]
172: pub struct TraceConfig {
173:     pub z_seed: f32,
174:     pub z_cont: f32,
175:     pub z_ext: f32,
176:     pub step_nm: f32,
177:     pub max_gap_nm: f32,
178:     pub min_arc_nm: f32,
179:     pub min_verified_z: f32,
180:     pub paint_r_nm: f32,
181:     pub claim_r_nm: f32,
182: }
183: 
184: impl TraceConfig {
185:     pub fn for_spacing(fine_grid: bool) -> Self {
186:         if fine_grid {
187:             Self {
188:                 z_seed: 4.95,
189:                 z_cont: 1.95,
190:                 z_ext: 1.40,
191:                 step_nm: 2.5,
192:                 max_gap_nm: 18.0,
193:                 min_arc_nm: 78.0,
194:                 min_verified_z: 6.40,
195:                 paint_r_nm: 2.0,
196:                 claim_r_nm: 3.8,
197:             }
198:         } else {
199:             Self {
200:                 z_seed: 5.15,
201:                 z_cont: 2.00,
202:                 z_ext: 1.45,
203:                 step_nm: 3.0,
204:                 max_gap_nm: 18.0,
205:                 min_arc_nm: 84.0,
206:                 min_verified_z: 6.60,
207:                 paint_r_nm: 2.5,
208:                 claim_r_nm: 4.4,
209:             }
210:         }
211:     }
212: }
213: 
214: /// Runs both thick hollow/bundle microtubule detection and fine-scale thin filament / actin-bundle
215: /// detection (Tri-Party Reconciled v5 + Pillar 0 Pyramid + Pillar 1 Gap Completion).
216: pub fn detect_rods(
217:     raw_vol: &[f32],
218:     pos_std_vol: &[f32],
219:     n: [usize; 3],
220:     apix_a: [f32; 3],
221:     dark_density: bool,
222:     exclude_mask: &[bool],
223:     detect_thin: bool,
224:     progress: &(dyn Fn(&str, usize, usize) + Sync),
225: ) -> RodResult {
```

```rust
// autoseg/rods.rs:475-550
475:     vol: &[f32],
476:     dims: [usize; 3],
477:     apix_nm: [f32; 3],
478:     sigma1_nm: f32,
479:     sigma2_nm: f32,
480: ) -> (Vec<f32>, Vec<f32>, [usize; 3]) {
481:     let [mx, my, mz] = dims;
482:     // Ensure physical block side >= ~72 nm whenever grid permits so 56-64 nm analytical line PSD
483:     // kernels NEVER suffer periodic wrap-around aliasing on fine (~6 Å/px) bin1 grids!
484:     let pick_blk = |dim: usize, apix: f32| -> usize {
485:         if dim >= 128 && apix < 0.85 {
486:             128
487:         } else if dim >= 64 {
488:             64
489:         } else if dim >= 32 {
490:             32
491:         } else {
492:             16
493:         }
494:     };
495:     let bx = pick_blk(mx, apix_nm[0]);
496:     let by = pick_blk(my, apix_nm[1]);
497:     let bz = pick_blk(mz, apix_nm[2]);
498:     let blk_dims = [bx, by, bz];
499:     let b_len = bx * by * bz;
500: 
501:     let hann1 = |n: usize| -> Vec<f32> {
502:         (0..n).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / n as f32).cos()).collect()
503:     };
504:     let wx = hann1(bx);
505:     let wy = hann1(by);
506:     let wz = hann1(bz);
507:     let mut win = vec![0f32; b_len];
508:     let mut win_norm = 0.0f64;
509:     for z in 0..bz {
510:         for y in 0..by {
511:             let wzy = wz[z] * wy[y];
512:             for x in 0..bx {
513:                 let w = wzy * wx[x];
514:                 win[(z * by + y) * bx + x] = w;
515:                 win_norm += (w as f64) * (w as f64);
516:             }
517:         }
518:     }
519:     let inv_win_norm = (1.0 / win_norm.max(1e-9)) as f32;
520: 
521:     let block_starts = |dim: usize, b: usize| -> Vec<usize> {
522:         if dim <= b {
523:             return vec![0];
524:         }
525:         let step = (b / 2).max(1);
526:         let mut s: Vec<usize> = (0..=dim - b).step_by(step).collect();
527:         if *s.last().unwrap() != dim - b {
528:             s.push(dim - b);
529:         }
530:         // Cap to ~6 starts per axis to keep block PSD fast (< 150 ms)
531:         if s.len() > 6 {
532:             let stride = (s.len() as f32 / 6.0).ceil() as usize;
533:             s = s.into_iter().step_by(stride.max(1)).collect();
534:         }
535:         s
536:     };
537:     let xs = block_starts(mx, bx);
538:     let ys = block_starts(my, by);
539:     let zs = block_starts(mz, bz);
540:     let mut coords = Vec::with_capacity(xs.len() * ys.len() * zs.len());
541:     for &z0 in &zs {
542:         for &y0 in &ys {
543:             for &x0 in &xs {
544:                 coords.push((x0, y0, z0));
545:             }
546:         }
547:     }
548: 
549:     let fx_b = Fft::new(bx);
550:     let fy_b = Fft::new(by);
```

```rust
// autoseg/rods.rs:700-745
700:         }
701:     }
702:     let n_shells = 32usize;
703:     let mut shells: Vec<Vec<f32>> = vec![Vec::new(); n_shells];
704:     for i in 0..b_len {
705:         let b = ((kr_b[i] / (k_max + 1e-6)) * n_shells as f32) as usize;
706:         shells[b.min(n_shells - 1)].push(p_bg[i]);
707:     }
708:     let mut shell_med = vec![1e-6f32; n_shells];
709:     for (s, v) in shells.iter_mut().enumerate() {
710:         if !v.is_empty() {
711:             v.sort_unstable_by(f32::total_cmp);
712:             shell_med[s] = v[v.len() / 2].max(1e-8);
713:         }
714:     }
715:     let mut sorted_sm = shell_med.clone();
716:     sorted_sm.sort_unstable_by(f32::total_cmp);
717:     let rad_floor = sorted_sm[n_shells / 5].max(1e-8);
718:     let rad_ref = sorted_sm[n_shells / 2].max(1e-8);
719: 
720:     // Compute exact whitening gain W_b and effective filtered background PSD S_eff on blk_dims
721:     let two_pi2 = 2.0 * PI * PI;
722:     let mut w_blk = vec![0f32; b_len];
723:     let mut s_eff_blk = vec![0f32; b_len];
724:     for i in 0..b_len {
725:         let kr = kr_b[i];
726:         let k2 = kr * kr;
727:         let b = (((kr / (k_max + 1e-6)) * n_shells as f32) as usize).min(n_shells - 1);
728:         let rmed = shell_med[b];
729:         let pb = p_bg[i];
730:         let alive = if pb >= 0.01 * rmed { 1.0f32 } else { 0.0f32 };
731:         let p_eff = 0.85 * pb + 0.15 * rmed;
732:         let w_rel = (rmed / p_eff.max(1e-8)).sqrt().clamp(0.35, 2.0) * alive;
733:         let w_rad = (rad_ref / rmed.max(rad_floor)).sqrt().clamp(0.5, 2.0);
734:         let h_dog = (-two_pi2 * sigma1_nm * sigma1_nm * k2).exp()
735:             - (-two_pi2 * sigma2_nm * sigma2_nm * k2).exp();
736:         let hw = h_dog * w_rel * w_rad;
737:         w_blk[i] = w_rel * w_rad;
738:         s_eff_blk[i] = pb * hw * hw;
739:     }
740: 
741:     // Pad volume to next power-of-2 with smooth mirror-reflection padding (ZERO edge-wrap artifacts!)
742:     let pad_r = 8usize;
743:     let px = next_pow2_min(mx + 2 * pad_r, 32);
744:     let py = next_pow2_min(my + 2 * pad_r, 32);
745:     let pz = next_pow2_min(mz + 2 * pad_r, 16);
```

```rust
// autoseg/rods.rs:950-1085
950:     let two_pi = 2.0 * PI;
951:     let inv_m = 1.0 / 16.0f32;
952:     let mut sds: Vec<f32> = offsets
953:         .par_iter()
954:         .map(|offs| {
955:             let mut var_num = 0.0f64;
956:             for &([kx, ky, kz], s) in &freqs {
957:                 let mut hr = 0.0f32;
958:                 let mut hi = 0.0f32;
959:                 for o in offs {
960:                     let ph = -two_pi
961:                         * (kx * o[0] as f32 * apix_nm[0]
962:                             + ky * o[1] as f32 * apix_nm[1]
963:                             + kz * o[2] as f32 * apix_nm[2]);
964:                     hr += ph.cos();
965:                     hi += ph.sin();
966:                 }
967:                 let h2 = (hr * hr + hi * hi) * (inv_m * inv_m);
968:                 var_num += (s as f64) * (h2 as f64);
969:             }
970:             ((var_num / total_s) as f32).sqrt()
971:         })
972:         .collect();
973:     let mut sorted = sds.clone();
974:     sorted.sort_unstable_by(f32::total_cmp);
975:     let floor = (sorted[sorted.len() / 2] * 0.5).max(0.10);
976:     for v in &mut sds {
977:         if !v.is_finite() || *v < floor {
978:             *v = floor;
979:         }
980:     }
981:     sds
982: }
983: 
984: /// Computes exact per-direction analytical null SDs of the 24 nm (7-tap `[-12, -8, -4, 0, 4, 8, 12]` nm)
985: /// direction-locked verification average across all 136 hemisphere directions directly from `s_eff_blk`.
986: /// Returns `(verify_dir_sds, median_verify_block_sd)`.
987: fn analytical_verify_dir_sds(
988:     s_eff_blk: &[f32],
989:     blk_dims: [usize; 3],
990:     apix_nm: [f32; 3],
991:     dirs: &[[f32; 3]],
992: ) -> (Vec<f32>, f32) {
993:     let [bx, by, bz] = blk_dims;
994:     let step = if bx >= 128 { 4 } else if bx >= 64 { 2 } else { 1 };
995:     let mut freqs: Vec<([f32; 3], f32)> = Vec::new();
996:     let mut total_s = 0.0f64;
997:     for z in (0..bz).step_by(step) {
998:         let kz = fft_freq(z, bz, apix_nm[2]);
999:         for y in (0..by).step_by(step) {
1000:             let ky = fft_freq(y, by, apix_nm[1]);
1001:             for x in (0..bx).step_by(step) {
1002:                 let s = s_eff_blk[(z * by + y) * bx + x];
1003:                 if s > 0.0 {
1004:                     let kx = fft_freq(x, bx, apix_nm[0]);
1005:                     freqs.push(([kx, ky, kz], s));
1006:                     total_s += s as f64;
1007:                 }
1008:             }
1009:         }
1010:     }
1011:     if total_s <= 1e-12 {
1012:         return (vec![0.55; dirs.len()], 0.55);
1013:     }
1014:     const TAPS_NM: [f32; 7] = [-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0];
1015:     let two_pi = 2.0 * PI;
1016:     let inv_m = 1.0 / 7.0f32;
1017:     let mut sds: Vec<f32> = dirs
1018:         .par_iter()
1019:         .map(|&u| {
1020:             let mut var_num = 0.0f64;
1021:             for &([kx, ky, kz], s) in &freqs {
1022:                 let k_dot_u = kx * u[0] + ky * u[1] + kz * u[2];
1023:                 let mut hr = 0.0f32;
1024:                 let mut hi = 0.0f32;
1025:                 for &d_nm in &TAPS_NM {
1026:                     let ph = -two_pi * k_dot_u * d_nm;
1027:                     hr += ph.cos();
1028:                     hi += ph.sin();
1029:                 }
1030:                 let h2 = (hr * hr + hi * hi) * (inv_m * inv_m);
1031:                 var_num += (s as f64) * (h2 as f64);
1032:             }
1033:             ((var_num / total_s) as f32).sqrt().clamp(0.30, 1.15)
1034:         })
1035:         .collect();
1036:     let mut sorted = sds.clone();
1037:     sorted.sort_unstable_by(f32::total_cmp);
1038:     let med = sorted[sorted.len() / 2].clamp(0.42, 0.92);
1039:     let floor = (med * 0.85).max(0.30);
1040:     for v in &mut sds {
1041:         if !v.is_finite() || *v < floor {
1042:             *v = floor;
1043:         }
1044:     }
1045:     (sds, med)
1046: }
1047: 
1048: /// Builds two orthogonal unit vectors `(w1, w2)` perpendicular to unit tangent `u`,
1049: /// with `w1` lying in the XY plane whenever possible (aligning `w2` with missing-wedge Z).
1050: #[inline]
1051: fn ortho_frame(u: [f32; 3]) -> ([f32; 3], [f32; 3]) {
1052:     let xy_l = (u[0] * u[0] + u[1] * u[1]).sqrt();
1053:     let w1 = if xy_l > 1e-4 {
1054:         [-u[1] / xy_l, u[0] / xy_l, 0.0]
1055:     } else {
1056:         [1.0, 0.0, 0.0]
1057:     };
1058:     let w2 = [
1059:         u[1] * w1[2] - u[2] * w1[1],
1060:         u[2] * w1[0] - u[0] * w1[2],
1061:         u[0] * w1[1] - u[1] * w1[0],
1062:     ];
1063:     let l2 = (w2[0] * w2[0] + w2[1] * w2[1] + w2[2] * w2[2]).sqrt().max(1e-6);
1064:     (w1, [w2[0] / l2, w2[1] / l2, w2[2] / l2])
1065: }
1066: 
1067: /// Builds Phase-1 Classical v5 calibrated `FilamentEvidenceField`.
1068: fn build_classical_v5_evidence(
1069:     pos_std_vol: &[f32],
1070:     n: [usize; 3],
1071:     apix_a: [f32; 3],
1072:     exclude_mask: &[bool],
1073:     mt_mask: &[bool],
1074:     use_cfar: bool,
1075: ) -> Option<FilamentEvidenceField> {
1076:     let mean_px = (apix_a[0] + apix_a[1] + apix_a[2]) / 3.0;
1077:     let use_fine_grid = mean_px < 11.5;
1078: 
1079:     // Medium physical grid (~11.5–15 Å/px): keep Nav42 (7.63 Å/px) at ~11.5 Å/px so 10 nm
1080:     // tightly-packed microvillus bundles stay crisp (~8.7 px pitch, zero bundle smearing!)
1081:     let (m_med, med_apix_a) = if mean_px >= 11.5 {
1082:         work_grid_dims(n, apix_a, mean_px, 56_000_000)
1083:     } else {
1084:         work_grid_dims(n, apix_a, 11.5, 36_000_000)
1085:     };
```

```rust
// autoseg/rods.rs:1125-1175
1125:         }
1126:     });
1127: 
1128:     // 1. 64³ Block-Quantile 3D Directional Whitening + Isotropic Band-Pass DoG (2.0 / 3.2 nm)
1129:     let (filt_med_raw, s_eff_blk, blk_dims) =
1130:         block_quantile_whitened_dog_3d(&med_vol, m_med, med_apix_nm, 2.0, 3.2);
1131:     // Soft-saturate whitened DoG (`3.5 * tanh(v / 3.5)`) so a single +19σ gold bead, membrane edge,
1132:     // or Z-beam streak cannot hijack a 12-tap line integral or 24 nm block sum, while normal
1133:     // cryo-ET filaments (0.5–2.5σ) remain strictly linear!
1134:     let filt_med: Vec<f32> = filt_med_raw
1135:         .par_iter()
1136:         .map(|&v| 3.5 * (v / 3.5).tanh())
1137:         .collect();
1138:     drop(filt_med_raw);
1139: 
1140:     // Smooth 6 nm field for true axial-bump sphere competition (Astra R2: l_tube vs l_bead!
1141:     // A 25 nm ribosome peaks at s=0 and drops sharply at ±18 nm along u; a continuous 20-30 nm
1142:     // actin bundle is FLAT along u -> ZERO self-suppression on packed bundles!)
1143:     let inv_ax = 1.0 / med_apix_nm[0];
1144:     let inv_ay = 1.0 / med_apix_nm[1];
1145:     let inv_az = 1.0 / med_apix_nm[2];
1146:     let mut g_sphere = gauss3_aniso(
1147:         &med_vol,
1148:         m_med,
1149:         [(6.0 * inv_ax).max(1.2) as f64, (6.0 * inv_ay).max(1.2) as f64, (6.0 * inv_az).max(1.2) as f64],
1150:     );
1151:     drop(med_vol);
1152:     let (gs_m, gs_s) = robust_median_mad(&g_sphere);
1153:     let inv_gss = 1.0 / gs_s.max(1e-6);
1154:     g_sphere.par_iter_mut().for_each(|v| *v = (*v - gs_m) * inv_gss);
1155: 
1156:     // 2. Streaming 136-Direction 4-Disjoint-Subsegment Linear Line Scan (L = 64 nm, 16 taps!)
1157:     // Longer 64 nm aperture boosts real long F-actin SNR (+21%) while killing 25 nm cytoplasmic ribosome chains!
1158:     let l_nm = 64.0f32;
1159:     let mut tap_s_nm = [0.0f32; 16];
1160:     let sub_len = l_nm / 4.0;
1161:     let dt = sub_len / 4.0;
1162:     for k in 0..16 {
1163:         tap_s_nm[k] = -0.5 * l_nm + (k as f32 + 0.5) * dt;
1164:     }
1165:     let dirs = build_hemisphere_dirs();
1166: 
1167:     // Precompute integer voxel offsets `[dx, dy, dz]` for all 136 dirs × 16 taps (blazing fast inner loop!)
1168:     let offsets: Vec<[[isize; 3]; 16]> = dirs
1169:         .iter()
1170:         .map(|u| {
1171:             let mut arr = [[0isize; 3]; 16];
1172:             for k in 0..16 {
1173:                 arr[k] = [
1174:                     (tap_s_nm[k] * u[0] * inv_ax).round() as isize,
1175:                     (tap_s_nm[k] * u[1] * inv_ay).round() as isize,
```

```rust
// autoseg/rods.rs:1320-1455
1320:                                 sec_z = z_k;
1321:                                 sec_k = k;
1322:                                 sec_min4 = subs[0].min(subs[1]).min(subs[2]).min(subs[3]) * inv_sd;
1323:                             }
1324:                         }
1325:                     }
1326: 
1327:                     // Exact Uncapped Off-Axis Directional RMS (`|u_k · u_best| < 0.76`, strictly >40° off-axis!):
1328:                     // Equalizes local noise amplitude between empty ice (`std=0.75`) and dense ribosome
1329:                     // cytoplasm (`std=1.45` -> 1.93x inflation!) with ZERO self-suppression inside parallel
1330:                     // microvillus actin bundles (where all off-axis lines cross alternating +- valleys)!
1331:                     let u_best = dirs[best_k];
1332:                     let has_sec = sec_z >= 3.5;
1333:                     let u_sec = dirs[sec_k];
1334:                     let mut off_sq = 0.0f32;
1335:                     let mut off_cnt = 0usize;
1336:                     for k in 0..k_dirs {
1337:                         if !z_valid[k] {
1338:                             continue;
1339:                         }
1340:                         let uk = dirs[k];
1341:                         let d1 = (uk[0] * u_best[0] + uk[1] * u_best[1] + uk[2] * u_best[2]).abs();
1342:                         if d1 >= 0.76 {
1343:                             continue;
1344:                         }
1345:                         if has_sec {
1346:                             let d2 = (uk[0] * u_sec[0] + uk[1] * u_sec[1] + uk[2] * u_sec[2]).abs();
1347:                             if d2 >= 0.76 {
1348:                                 continue;
1349:                             }
1350:                         }
1351:                         off_sq += z_all[k] * z_all[k];
1352:                         off_cnt += 1;
1353:                     }
1354:                     let off_rms = if off_cnt >= 12 {
1355:                         (off_sq / off_cnt as f32).sqrt().max(1.0)
1356:                     } else {
1357:                         1.0
1358:                     };
1359:                     rms_p[row + x] = off_rms;
1360:                     let best_z_norm = best_z / off_rms;
1361:                     let best_min4_norm = best_min4 / off_rms;
1362: 
1363:                     if use_cfar {
1364:                         // 25th percentile of z_k^2 / 0.1015 (guaranteed off-axis even at 2-filament crossings!)
1365:                         z2_buf.sort_unstable_by(f32::total_cmp);
1366:                         cf_p[row + x] = (z2_buf[k_dirs / 4] / 0.1015).max(1.0);
1367:                     }
1368: 
1369:                     // 3-Way Nuisance Competition (v5.2 — off-axis-RMS invariant for long straight F-actin!):
1370:                     // (1) 4-subsegment continuity along 64 nm (rejects 25 nm ribosome chains & gold starbursts!)
1371:                     if best_z_norm < 1.80 || best_min4_norm <= 0.0 || best_min4_norm < 0.28 * best_z_norm {
1372:                         continue;
1373:                     }
1374:                     // (2) 2D XY Linearity tensor (stricter 0.56: kills isotropic cytoplasmic ribosome soup!)
1375:                     let tr = mxx + myy;
1376:                     let df = mxx - myy;
1377:                     let disc = (df * df + 4.0 * mxy * mxy).sqrt();
1378:                     let l1 = 0.5 * (tr + disc);
1379:                     let l2 = (0.5 * (tr - disc)).max(0.0);
1380:                     let lin2d = if l1 > 1e-6 { (l1 - l2) / l1 } else { 0.0 };
1381:                     if lin2d < 0.56 {
1382:                         continue;
1383:                     }
1384:                     // (3) Vertical Z-beam streak competitor + XY transverse valley contrast along the 64 nm line!
1385:                     let mut z_vert_sum = 0.0f32;
1386:                     let mut z_vert_cnt = 0usize;
1387:                     for &d_nm in &tap_s_nm {
1388:                         let qz = zi + (d_nm * inv_az).round() as isize;
1389:                         if qz >= 0 && qz < mzi {
1390:                             z_vert_sum += filt_med[(qz as usize * my + y) * mx + x];
1391:                             z_vert_cnt += 1;
1392:                         }
1393:                     }
1394:                     if z_vert_cnt >= 6 {
1395:                         let z_vert = (z_vert_sum / z_vert_cnt as f32) / dir_sds[best_k];
1396:                         if z_vert > 0.85 * best_z {
1397:                             continue;
1398:                         }
1399:                     }
1400:                     let t1 = trans_offsets[best_k];
1401:                     let xf = x as f32;
1402:                     let yf = y as f32;
1403:                     let zf = z as f32;
1404:                     let p1p = sample_trilinear_m(&filt_med, m_med, xf + t1[0], yf + t1[1], zf + t1[2]).unwrap_or(c_val);
1405:                     let p1n = sample_trilinear_m(&filt_med, m_med, xf - t1[0], yf - t1[1], zf - t1[2]).unwrap_or(c_val);
1406:                     if c_val <= 0.5 * (p1p + p1n) + 0.14 {
1407:                         continue;
1408:                     }
1409:                     // Check line-integrated XY flanking valleys along ±4.2 nm (4 sample points along u)
1410:                     let mut flank_sum = 0.0f32;
1411:                     let mut line_c_sum = 0.0f32;
1412:                     for &s_nm in &[-20.0f32, -7.0, 7.0, 20.0] {
1413:                         let lx = xf + s_nm * u_best[0] * inv_ax;
1414:                         let ly = yf + s_nm * u_best[1] * inv_ay;
1415:                         let lz = zf + s_nm * u_best[2] * inv_az;
1416:                         line_c_sum += sample_trilinear_m(&filt_med, m_med, lx, ly, lz).unwrap_or(0.0);
1417:                         let fp = sample_trilinear_m(&filt_med, m_med, lx + t1[0], ly + t1[1], lz + t1[2]).unwrap_or(0.0);
1418:                         let fn_ = sample_trilinear_m(&filt_med, m_med, lx - t1[0], ly - t1[1], lz - t1[2]).unwrap_or(0.0);
1419:                         flank_sum += 0.5 * (fp + fn_);
1420:                     }
1421:                     if (line_c_sum - flank_sum) * 0.25 < 0.32 * off_rms {
1422:                         continue;
1423:                     }
1424:                     // (4) Axial-bump ribosome sphere competition
1425:                     let gs0 = g_sphere[i];
1426:                     let gsp = sample_trilinear_m(
1427:                         &g_sphere,
1428:                         m_med,
1429:                         xf + 18.0 * u_best[0] * inv_ax,
1430:                         yf + 18.0 * u_best[1] * inv_ay,
1431:                         zf + 18.0 * u_best[2] * inv_az,
1432:                     )
1433:                     .unwrap_or(gs0);
1434:                     let gsn = sample_trilinear_m(
1435:                         &g_sphere,
1436:                         m_med,
1437:                         xf - 18.0 * u_best[0] * inv_ax,
1438:                         yf - 18.0 * u_best[1] * inv_ay,
1439:                         zf - 18.0 * u_best[2] * inv_az,
1440:                     )
1441:                     .unwrap_or(gs0);
1442:                     let bead_bump = (gs0 - 0.5 * (gsp + gsn)).max(0.0);
1443:                     let score = if bead_bump > 1.8 {
1444:                         (best_z_norm - 0.65 * (bead_bump - 1.8)).max(0.0)
1445:                     } else {
1446:                         best_z_norm
1447:                     };
1448:                     if score > 0.0 {
1449:                         sc_p[row + x] = score;
1450:                         d1_p[row + x] = dirs[best_k];
1451:                         let sec_z_norm = sec_z / off_rms;
1452:                         let sec_min4_norm = sec_min4 / off_rms;
1453:                         if sec_z_norm >= 3.5 && sec_min4_norm > 0.0 && sec_min4_norm >= 0.28 * sec_z_norm {
1454:                             d2_p[row + x] = dirs[sec_k];
1455:                         }
```

```rust
// autoseg/rods.rs:1560-1755
1560:     // Exact exclusion mask on fine grid (no extra 1-vox dilation carving into shaft outer actin ring!)
1561:     let mut excl_fine = vec![false; fine_len];
1562:     excl_fine.par_chunks_mut(fx * fy).enumerate().for_each(|(z, plane)| {
1563:         let nz_i = (((z as f64 + 0.5) * n[2] as f64 / fz as f64) as usize).min(n[2] - 1);
1564:         for y in 0..fy {
1565:             let ny_i = (((y as f64 + 0.5) * n[1] as f64 / fy as f64) as usize).min(n[1] - 1);
1566:             let row = y * fx;
1567:             for x in 0..fx {
1568:                 let nx_i = (((x as f64 + 0.5) * n[0] as f64 / fx as f64) as usize).min(n[0] - 1);
1569:                 let idx = (nz_i * n[1] + ny_i) * n[0] + nx_i;
1570:                 plane[row + x] = exclude_mask[idx] || mt_mask[idx];
1571:             }
1572:         }
1573:     });
1574: 
1575:     // Upsample coarse/medium whitened score + orientations & gate strictly by fine transverse ridge crest!
1576:     // (Hao's Multi-Scale Pyramid rule: medium provides denoised high-SNR orientation & score,
1577:     //  fine provides razor-sharp individual 7 nm transverse peaks — NEVER smears into a brick!)
1578:     let mut score_fine = vec![0f32; fine_len];
1579:     let mut dir1_fine = vec![[0f32; 3]; fine_len];
1580:     let mut dir2_fine = vec![[0f32; 3]; fine_len];
1581:     let mut verify_fine = vec![0f32; fine_len];
1582:     let f_plane = fx * fy;
1583: 
1584:     score_fine
1585:         .par_chunks_mut(f_plane)
1586:         .zip(dir1_fine.par_chunks_mut(f_plane))
1587:         .zip(dir2_fine.par_chunks_mut(f_plane))
1588:         .zip(verify_fine.par_chunks_mut(f_plane))
1589:         .enumerate()
1590:         .for_each(|(z, (((sc_p, d1_p), d2_p), vf_p))| {
1591:             let zm = ((z as f32 + 0.5) * mz as f32 / fz as f32 - 0.5).clamp(0.0, (mz - 1) as f32);
1592:             let zmi = (zm.round() as usize).min(mz - 1);
1593:             for y in 0..fy {
1594:                 let ym = ((y as f32 + 0.5) * my as f32 / fy as f32 - 0.5).clamp(0.0, (my - 1) as f32);
1595:                 let ymi = (ym.round() as usize).min(my - 1);
1596:                 let row = y * fx;
1597:                 for x in 0..fx {
1598:                     let xm = ((x as f32 + 0.5) * mx as f32 / fx as f32 - 0.5).clamp(0.0, (mx - 1) as f32);
1599:                     let xmi = (xm.round() as usize).min(mx - 1);
1600:                     let mi = (zmi * my + ymi) * mx + xmi;
1601:                     let fi = z * f_plane + row + x;
1602:                     let vf_here = sample_trilinear_m(&verify_med, m_med, xm, ym, zm).unwrap_or(0.0);
1603:                     vf_p[row + x] = vf_here;
1604:                     if excl_fine[fi] {
1605:                         continue;
1606:                     }
1607:                     let sm = sample_trilinear_m(&score_med, m_med, xm, ym, zm).unwrap_or(0.0);
1608:                     if sm <= 0.5 {
1609:                         continue;
1610:                     }
1611:                     // Gate by fine-scale positive ridge & local fine 28 nm line support along medium tangent!
1612:                     let u = dir1_med[mi];
1613:                     let ul = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
1614:                     if ul < 0.5 {
1615:                         continue;
1616:                     }
1617:                     // Blend whitened verify_med + fine_dog so smooth Wiener tomograms (Nav42) keep full ridge contrast!
1618:                     let rf = 0.55 * fine_dog[fi] + 0.45 * vf_here;
1619:                     if rf <= 0.05 {
1620:                         continue;
1621:                     }
1622:                     // Quick 5-tap fine-grid line check (±12 nm along u) + ±4.5 nm transverse contrast
1623:                     let mut fl_sum = rf;
1624:                     for &d_nm in &[-12.0f32, -6.0, 6.0, 12.0] {
1625:                         fl_sum += sample_trilinear_m(
1626:                             &fine_dog,
1627:                             m_fine,
1628:                             x as f32 + d_nm * u[0] * ifx,
1629:                             y as f32 + d_nm * u[1] * ify,
1630:                             z as f32 + d_nm * u[2] * ifz,
1631:                         )
1632:                         .unwrap_or(0.0);
1633:                     }
1634:                     let fl_mean = fl_sum * 0.2;
1635:                     let (w1, _) = ortho_frame(u);
1636:                     let fp = sample_trilinear_m(
1637:                         &fine_dog,
1638:                         m_fine,
1639:                         x as f32 + 4.5 * w1[0] * ifx,
1640:                         y as f32 + 4.5 * w1[1] * ify,
1641:                         z as f32 + 4.5 * w1[2] * ifz,
1642:                     )
1643:                     .unwrap_or(0.0);
1644:                     let fn_ = sample_trilinear_m(
1645:                         &fine_dog,
1646:                         m_fine,
1647:                         x as f32 - 4.5 * w1[0] * ifx,
1648:                         y as f32 - 4.5 * w1[1] * ify,
1649:                         z as f32 - 4.5 * w1[2] * ifz,
1650:                     )
1651:                     .unwrap_or(0.0);
1652:                     if fl_mean > 0.10 && rf > 0.5 * (fp + fn_) {
1653:                         // Fuse medium high-SNR score with fine transverse peak modulation (bounded!)
1654:                         let fine_boost = (0.25 * fl_mean).clamp(-0.5, 0.8);
1655:                         sc_p[row + x] = (sm + fine_boost).max(0.0);
1656:                         d1_p[row + x] = u;
1657:                         d2_p[row + x] = dir2_med[mi];
1658:                     }
1659:                 }
1660:             }
1661:         });
1662: 
1663:     // Blend whitened `verify_fine` into `fine_dog` ridge field so smooth Wiener tomograms (Nav42)
1664:     // keep crisp transverse valleys between tightly packed 10 nm microvillus strands!
1665:     fine_dog.par_iter_mut().zip(verify_fine.par_iter()).for_each(|(r, &v)| {
1666:         *r = 0.50 * (*r) + 0.50 * v;
1667:     });
1668: 
1669:     Some(FilamentEvidenceField {
1670:         dims: m_fine,
1671:         apix_nm: fine_apix_nm,
1672:         score: score_fine,
1673:         ridge: fine_dog,
1674:         dir1: dir1_fine,
1675:         dir2: dir2_fine,
1676:         verify_filt: verify_fine,
1677:         verify_block_sd,
1678:         verify_dir_sds,
1679:         neural_primary: false,
1680:         excl: excl_fine,
1681:     })
1682: }
1683: 
1684: /// Builds a high-frequency Level-2 (`bin1`, `<= 6.0 Å/px`) ROI `FilamentEvidenceField`
1685: /// strictly around guide tracks (`L0/L1`), working at `~6.0 Å/px` (1.6× sharper than `bin2` while
1686: /// stripping pure high-frequency shot noise above 12 Å Nyquist and eliminating periodic PSD
1687: /// wrap-around aliasing via 128³ `>= 72 nm` blocks), with matched `(1.8 / 3.0 nm)` DoG scales and
1688: /// exact per-direction null variance calibration.
1689: fn build_bin1_fine_evidence_roi(
1690:     roi_vol: &[f32],
1691:     roi_dims: [usize; 3],
1692:     apix_a: [f32; 3],
1693:     roi_excl: &[bool],
1694: ) -> Option<FilamentEvidenceField> {
1695:     let mean_px = (apix_a[0] + apix_a[1] + apix_a[2]) / 3.0;
1696:     let (m_grid, g_apix_a) = work_grid_dims(roi_dims, apix_a, mean_px.max(6.0), 28_000_000);
1697:     let [mx, my, mz] = m_grid;
1698:     if mx < 16 || my < 16 || mz < 8 {
1699:         return None;
1700:     }
1701:     let glen = mx * my * mz;
1702:     let g_apix_nm = [
1703:         (g_apix_a[0] * 0.1).max(0.05),
1704:         (g_apix_a[1] * 0.1).max(0.05),
1705:         (g_apix_a[2] * 0.1).max(0.05),
1706:     ];
1707: 
1708:     let mut g_vol = if m_grid == roi_dims {
1709:         roi_vol.to_vec()
1710:     } else {
1711:         resample_box(roi_vol, roi_dims, m_grid)
1712:     };
1713:     let (w_med, w_sd) = robust_median_mad(&g_vol);
1714:     if !w_sd.is_finite() || w_sd < 1e-9 {
1715:         return None;
1716:     }
1717:     let inv_wsd = 1.0 / w_sd;
1718:     g_vol.par_iter_mut().for_each(|v| {
1719:         if v.is_finite() {
1720:             let z = (*v - w_med) * inv_wsd;
1721:             *v = 4.5 * (z / 4.5).tanh();
1722:         } else {
1723:             *v = 0.0;
1724:         }
1725:     });
1726: 
1727:     let mut excl_raw = vec![false; glen];
1728:     if m_grid == roi_dims {
1729:         excl_raw.copy_from_slice(roi_excl);
1730:     } else {
1731:         excl_raw.par_chunks_mut(mx * my).enumerate().for_each(|(z, plane)| {
1732:             let nz_i = (((z as f64 + 0.5) * roi_dims[2] as f64 / mz as f64) as usize).min(roi_dims[2] - 1);
1733:             for y in 0..my {
1734:                 let ny_i = (((y as f64 + 0.5) * roi_dims[1] as f64 / my as f64) as usize).min(roi_dims[1] - 1);
1735:                 let row = y * mx;
1736:                 for x in 0..mx {
1737:                     let nx_i = (((x as f64 + 0.5) * roi_dims[0] as f64 / mx as f64) as usize).min(roi_dims[0] - 1);
1738:                     plane[row + x] = roi_excl[(nz_i * roi_dims[1] + ny_i) * roi_dims[0] + nx_i];
1739:                 }
1740:             }
1741:         });
1742:     }
1743:     let excl_g = excl_raw;
1744: 
1745:     // Matched high-frequency bin1 directional whitening + DoG (1.8 nm, 3.0 nm) on ~6 Å/px grid
1746:     let (filt_raw, s_eff_blk, blk_dims) =
1747:         block_quantile_whitened_dog_3d(&g_vol, m_grid, g_apix_nm, 1.8, 3.0);
1748:     let filt: Vec<f32> = filt_raw
1749:         .par_iter()
1750:         .map(|&v| 3.5 * (v / 3.5).tanh())
1751:         .collect();
1752:     drop(filt_raw);
1753: 
1754:     let inv_ax = 1.0 / g_apix_nm[0];
1755:     let inv_ay = 1.0 / g_apix_nm[1];
```

```rust
// autoseg/rods.rs:2040-2410
2040:         ridge: verify_filt.clone(),
2041:         dir1,
2042:         dir2,
2043:         verify_filt,
2044:         verify_block_sd,
2045:         verify_dir_sds,
2046:         neural_primary: false,
2047:         excl: excl_g,
2048:     })
2049: }
2050: 
2051: /// Evaluates a direction-locked 24 nm (7-tap) line Z-score on `verify_filt` strictly along `u`!
2052: /// Unlike `max_{136} z_k` (which has positive bias ~2.2 in pure noise), a direction-locked 1D line
2053: /// integral normalized by exact per-direction `verify_sd_for_dir(u)` has 1-DOF null mean 0 and SD 1
2054: /// even along stationary missing-wedge / tilt-axis streak directions!
2055: #[inline]
2056: fn direction_locked_z(ev: &FilamentEvidenceField, p: [f32; 3], u: [f32; 3]) -> f32 {
2057:     let inv_ax = 1.0 / ev.apix_nm[0];
2058:     let inv_ay = 1.0 / ev.apix_nm[1];
2059:     let inv_az = 1.0 / ev.apix_nm[2];
2060:     const TAPS: [f32; 7] = [-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0];
2061:     let mut sum = 0.0f32;
2062:     let mut cnt = 0usize;
2063:     for &d in &TAPS {
2064:         if let Some(v) = sample_trilinear_m(
2065:             &ev.verify_filt,
2066:             ev.dims,
2067:             p[0] + d * u[0] * inv_ax,
2068:             p[1] + d * u[1] * inv_ay,
2069:             p[2] + d * u[2] * inv_az,
2070:         ) {
2071:             sum += v;
2072:             cnt += 1;
2073:         }
2074:     }
2075:     if cnt < 4 {
2076:         return 0.0;
2077:     }
2078:     (sum / cnt as f32) / ev.verify_sd_for_dir(u)
2079: }
2080: 
2081: /// Shared Continuous 3D Polyline/ID Tracer (`J(P)`):
2082: /// Consumes ANY calibrated `FilamentEvidenceField` (Classical v5, Neural `TmvSegNet-F`, or Hybrid),
2083: /// traces bidirectional interior-seeded polylines with damped sub-voxel transverse recentering and
2084: /// crossing-preserving orientation matching, validates each track with **disjoint 24 nm physical
2085: /// blocks** on `verify_filt`, and paints both persistent-ID polylines and crisp physical masks.
2086: pub fn trace_filament_polylines(
2087:     ev: &FilamentEvidenceField,
2088:     cfg: &TraceConfig,
2089: ) -> (Vec<bool>, Vec<ThinFilamentTrack>) {
2090:     let [mx, my, mz] = ev.dims;
2091:     let len = mx * my * mz;
2092:     let inv_ax = 1.0 / ev.apix_nm[0];
2093:     let inv_ay = 1.0 / ev.apix_nm[1];
2094:     let inv_az = 1.0 / ev.apix_nm[2];
2095: 
2096:     // 1. Collect bilateral-verified transverse ridge NMS interior seeds
2097:     let mut seeds: Vec<(usize, f32)> = (1..mz.saturating_sub(1))
2098:         .into_par_iter()
2099:         .flat_map_iter(|z| {
2100:             let mut local = Vec::new();
2101:             let zf = z as f32;
2102:             for y in 1..my.saturating_sub(1) {
2103:                 let yf = y as f32;
2104:                 let row = y * mx;
2105:                 for x in 1..mx.saturating_sub(1) {
2106:                     let i = z * mx * my + row + x;
2107:                     let zv = ev.score[i];
2108:                     if zv < cfg.z_seed || ev.excl[i] {
2109:                         continue;
2110:                     }
2111:                     let u = ev.dir1[i];
2112:                     if u[0] * u[0] + u[1] * u[1] + u[2] * u[2] < 0.5 {
2113:                         continue;
2114:                     }
2115:                     let (w1, _) = ortho_frame(u);
2116:                     let xf = x as f32;
2117:                     let dx = 1.8 * w1[0] * inv_ax;
2118:                     let dy = 1.8 * w1[1] * inv_ay;
2119:                     let dz = 1.8 * w1[2] * inv_az;
2120:                     let r0 = ev.ridge[i];
2121:                     let rp = sample_trilinear_m(&ev.ridge, ev.dims, xf + dx, yf + dy, zf + dz).unwrap_or(f32::NEG_INFINITY);
2122:                     let rn = sample_trilinear_m(&ev.ridge, ev.dims, xf - dx, yf - dy, zf - dz).unwrap_or(f32::NEG_INFINITY);
2123:                     if r0 + 1e-4 < rp || r0 + 1e-4 < rn {
2124:                         continue;
2125:                     }
2126:                     // Bilateral interior check using 1-DOF direction-locked evidence (or neural score)!
2127:                     let pf = [xf + 16.0 * u[0] * inv_ax, yf + 16.0 * u[1] * inv_ay, zf + 16.0 * u[2] * inv_az];
2128:                     let pb = [xf - 16.0 * u[0] * inv_ax, yf - 16.0 * u[1] * inv_ay, zf - 16.0 * u[2] * inv_az];
2129:                     let (sf, sb) = if ev.neural_primary {
2130:                         (
2131:                             sample_trilinear_m(&ev.score, ev.dims, pf[0], pf[1], pf[2]).unwrap_or(0.0),
2132:                             sample_trilinear_m(&ev.score, ev.dims, pb[0], pb[1], pb[2]).unwrap_or(0.0),
2133:                         )
2134:                     } else {
2135:                         (direction_locked_z(ev, pf, u), direction_locked_z(ev, pb, u))
2136:                     };
2137:                     if sf >= cfg.z_ext && sb >= cfg.z_ext {
2138:                         local.push((i, zv));
2139:                     }
2140:                 }
2141:             }
2142:             local
2143:         })
2144:         .collect();
2145:     seeds.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
2146: 
2147:     let mut mask_w = vec![false; len];
2148:     // Orientation-aware claim buffer: stores `(track_id, claimed_tangent)` so crossing tracks (>35°) can pass through!
2149:     let mut claimed_id = vec![0u32; len];
2150:     let mut claimed_dir = vec![[0f32; 3]; len];
2151:     let mut tracks: Vec<ThinFilamentTrack> = Vec::new();
2152:     let mut next_id = 1u32;
2153: 
2154:     let max_steps_one_way = 220usize;
2155: 
2156:     let best_local_tan = |px: f32, py: f32, pz: f32, t_ref: [f32; 3]| -> Option<[f32; 3]> {
2157:         let ix = (px.round() as isize).clamp(0, mx as isize - 1) as usize;
2158:         let iy = (py.round() as isize).clamp(0, my as isize - 1) as usize;
2159:         let iz = (pz.round() as isize).clamp(0, mz as isize - 1) as usize;
2160:         let idx = (iz * my + iy) * mx + ix;
2161:         let mut best: Option<([f32; 3], f32)> = None;
2162:         for cand in [ev.dir1[idx], ev.dir2[idx]] {
2163:             let l2 = cand[0] * cand[0] + cand[1] * cand[1] + cand[2] * cand[2];
2164:             if l2 < 0.5 {
2165:                 continue;
2166:             }
2167:             let dot = cand[0] * t_ref[0] + cand[1] * t_ref[1] + cand[2] * t_ref[2];
2168:             let oriented = if dot < 0.0 { [-cand[0], -cand[1], -cand[2]] } else { cand };
2169:             let align = dot.abs();
2170:             if best.map_or(true, |(_, a)| align > a) {
2171:                 best = Some((oriented, align));
2172:             }
2173:         }
2174:         best.and_then(|(u, a)| if a >= 0.85 { Some(u) } else { None })
2175:     };
2176: 
2177:     for (seed_idx, _sv) in seeds {
2178:         let sz = seed_idx / (mx * my);
2179:         let rem = seed_idx % (mx * my);
2180:         let sy = rem / mx;
2181:         let sx = rem % mx;
2182:         let t0 = ev.dir1[seed_idx];
2183:         if claimed_id[seed_idx] != 0 {
2184:             let cd = claimed_dir[seed_idx];
2185:             if (cd[0] * t0[0] + cd[1] * t0[1] + cd[2] * t0[2]).abs() > 0.78 {
2186:                 continue;
2187:             }
2188:         }
2189: 
2190:         let trace_dir = |sign: f32| -> Vec<([f32; 3], f32)> {
2191:             let mut pts: Vec<([f32; 3], f32)> = Vec::new();
2192:             let mut cur = [sx as f32, sy as f32, sz as f32];
2193:             let mut t_cur = [t0[0] * sign, t0[1] * sign, t0[2] * sign];
2194:             let mut gap_nm = 0.0f32;
2195:             let mut weak_tail = 0usize;
2196: 
2197:             for _ in 0..max_steps_one_way {
2198:                 let mut pred = [
2199:                     cur[0] + cfg.step_nm * t_cur[0] * inv_ax,
2200:                     cur[1] + cfg.step_nm * t_cur[1] * inv_ay,
2201:                     cur[2] + cfg.step_nm * t_cur[2] * inv_az,
2202:                 ];
2203:                 if pred[0] < 1.0 || pred[1] < 1.0 || pred[2] < 1.0
2204:                     || pred[0] >= (mx - 1) as f32 || pred[1] >= (my - 1) as f32 || pred[2] >= (mz - 1) as f32
2205:                 {
2206:                     break;
2207:                 }
2208:                 // Damped sub-voxel transverse recenter strictly within <= 1.8 nm (< half of 10 nm pitch!)
2209:                 let (w1, w2) = ortho_frame(t_cur);
2210:                 let c_r = sample_trilinear_m(&ev.ridge, ev.dims, pred[0], pred[1], pred[2]).unwrap_or(0.0);
2211:                 let mut best_r = c_r;
2212:                 let mut best_p = pred;
2213:                 for &du1 in &[-1.8f32, -0.9, 0.0, 0.9, 1.8] {
2214:                     for &du2 in &[-1.2f32, 0.0, 1.2] {
2215:                         let qx = pred[0] + (du1 * w1[0] + du2 * w2[0]) * inv_ax;
2216:                         let qy = pred[1] + (du1 * w1[1] + du2 * w2[1]) * inv_ay;
2217:                         let qz = pred[2] + (du1 * w1[2] + du2 * w2[2]) * inv_az;
2218:                         if let Some(rv) = sample_trilinear_m(&ev.ridge, ev.dims, qx, qy, qz) {
2219:                             if rv > best_r + 0.12 {
2220:                                 best_r = rv;
2221:                                 best_p = [qx, qy, qz];
2222:                             }
2223:                         }
2224:                     }
2225:                 }
2226:                 if best_r > 0.0 && best_r > c_r + 0.12 {
2227:                     pred = [
2228:                         0.5 * pred[0] + 0.5 * best_p[0],
2229:                         0.5 * pred[1] + 0.5 * best_p[1],
2230:                         0.5 * pred[2] + 0.5 * best_p[2],
2231:                     ];
2232:                 }
2233: 
2234:                 let ix = (pred[0].round() as isize).clamp(0, mx as isize - 1) as usize;
2235:                 let iy = (pred[1].round() as isize).clamp(0, my as isize - 1) as usize;
2236:                 let iz = (pred[2].round() as isize).clamp(0, mz as isize - 1) as usize;
2237:                 let pidx = (iz * my + iy) * mx + ix;
2238:                 if ev.excl[pidx] {
2239:                     break;
2240:                 }
2241:                 if claimed_id[pidx] != 0 {
2242:                     let cd = claimed_dir[pidx];
2243:                     if (cd[0] * t_cur[0] + cd[1] * t_cur[1] + cd[2] * t_cur[2]).abs() > 0.78 {
2244:                         break;
2245:                     }
2246:                 }
2247: 
2248:                 // Smooth tangent update with angular turn penalty (Astra J(P))
2249:                 if let Some(tn) = best_local_tan(pred[0], pred[1], pred[2], t_cur) {
2250:                     let align = (tn[0] * t_cur[0] + tn[1] * t_cur[1] + tn[2] * t_cur[2]).clamp(-1.0, 1.0);
2251:                     let w_new = if align >= 0.96 { 0.38 } else { 0.20 };
2252:                     let bx = (1.0 - w_new) * t_cur[0] + w_new * tn[0];
2253:                     let by = (1.0 - w_new) * t_cur[1] + w_new * tn[1];
2254:                     let bz = (1.0 - w_new) * t_cur[2] + w_new * tn[2];
2255:                     let bl = (bx * bx + by * by + bz * bz).sqrt().max(1e-6);
2256:                     t_cur = [bx / bl, by / bl, bz / bl];
2257:                 }
2258:                 if t_cur[2].abs() > 0.78 {
2259:                     break;
2260:                 }
2261: 
2262:                 let z_here = if ev.neural_primary {
2263:                     sample_trilinear_m(&ev.score, ev.dims, pred[0], pred[1], pred[2]).unwrap_or(0.0)
2264:                 } else {
2265:                     direction_locked_z(ev, pred, t_cur)
2266:                 };
2267:                 // Allow one-sided endpoint extension down to z_ext when on positive ridge!
2268:                 let r_here = sample_trilinear_m(&ev.ridge, ev.dims, pred[0], pred[1], pred[2]).unwrap_or(0.0);
2269:                 if z_here >= cfg.z_cont || (z_here >= cfg.z_ext && r_here > 0.45) {
2270:                     gap_nm = 0.0;
2271:                     weak_tail = 0;
2272:                     pts.push((pred, z_here));
2273:                 } else {
2274:                     gap_nm += cfg.step_nm;
2275:                     if gap_nm > cfg.max_gap_nm {
2276:                         break;
2277:                     }
2278:                     weak_tail += 1;
2279:                     pts.push((pred, z_here));
2280:                 }
2281:                 cur = pred;
2282:             }
2283:             if weak_tail > 0 && weak_tail <= pts.len() {
2284:                 pts.truncate(pts.len() - weak_tail);
2285:             }
2286:             pts
2287:         };
2288: 
2289:         let mut back = trace_dir(-1.0);
2290:         back.reverse();
2291:         let fwd = trace_dir(1.0);
2292:         let mut full: Vec<([f32; 3], f32)> = Vec::with_capacity(back.len() + 1 + fwd.len());
2293:         full.extend(back);
2294:         full.push(([sx as f32, sy as f32, sz as f32], ev.score[seed_idx]));
2295:         full.extend(fwd);
2296: 
2297:         // Compute physical arc length, straightness/Z-angle, and DISJOINT 24 nm block verification score!
2298:         let mut arc_nm = 0.0f32;
2299:         let mut s_cum = Vec::with_capacity(full.len());
2300:         let mut score_sum = 0.0f32;
2301:         for w in 0..full.len() {
2302:             if w > 0 {
2303:                 let d0 = (full[w].0[0] - full[w - 1].0[0]) * ev.apix_nm[0];
2304:                 let d1 = (full[w].0[1] - full[w - 1].0[1]) * ev.apix_nm[1];
2305:                 let d2 = (full[w].0[2] - full[w - 1].0[2]) * ev.apix_nm[2];
2306:                 arc_nm += (d0 * d0 + d1 * d1 + d2 * d2).sqrt();
2307:             }
2308:             s_cum.push(arc_nm);
2309:             score_sum += full[w].1;
2310:         }
2311:         if arc_nm < cfg.min_arc_nm {
2312:             continue;
2313:         }
2314:         let end_d = [
2315:             (full.last().unwrap().0[0] - full[0].0[0]) * ev.apix_nm[0],
2316:             (full.last().unwrap().0[1] - full[0].0[1]) * ev.apix_nm[1],
2317:             (full.last().unwrap().0[2] - full[0].0[2]) * ev.apix_nm[2],
2318:         ];
2319:         let end_l = (end_d[0] * end_d[0] + end_d[1] * end_d[1] + end_d[2] * end_d[2]).sqrt().max(1e-5);
2320:         if (end_d[2].abs() / end_l) > 0.72 {
2321:             continue;
2322:         }
2323:         // Persistence-length straightness gate: F-actin (L_p ~ 10 um) stays straight over 80-300 nm;
2324:         // meandering tracks weaving through random cytoplasmic ribosomes fail straightness!
2325:         if (end_l / arc_nm.max(1e-5)) < 0.88 {
2326:             continue;
2327:         }
2328: 
2329:         // Disjoint 24 nm block verification along `verify_filt` (prevents 170x overlapping double-counting!)
2330:         // Also require point-wise positive continuity along the polyline (>= 72% of centerline points
2331:         // have verify_filt > 0) and cap per-block Z at 4.8 so a single crossing strand/bead cannot
2332:         // carry empty inter-strand valleys!
2333:         let block_len_nm = 24.0f32;
2334:         let n_blocks = (arc_nm / block_len_nm).floor().max(2.0) as usize;
2335:         let mut block_sum = vec![0.0f32; n_blocks];
2336:         let mut block_cnt = vec![0usize; n_blocks];
2337:         let mut pos_pts = 0usize;
2338:         for (idx, (pt, _)) in full.iter().enumerate() {
2339:             let b = ((s_cum[idx] / arc_nm.max(1e-5)) * n_blocks as f32).floor() as usize;
2340:             let b = b.min(n_blocks - 1);
2341:             let vf = sample_trilinear_m(&ev.verify_filt, ev.dims, pt[0], pt[1], pt[2]).unwrap_or(0.0);
2342:             if vf > 0.0 {
2343:                 pos_pts += 1;
2344:             }
2345:             block_sum[b] += vf;
2346:             block_cnt[b] += 1;
2347:         }
2348:         if !ev.neural_primary && pos_pts * 100 < full.len() * 72 {
2349:             continue;
2350:         }
2351:         let tr_u = [end_d[0] / end_l, end_d[1] / end_l, end_d[2] / end_l];
2352:         let dir_block_sd = ev.verify_sd_for_dir(tr_u);
2353:         let mut pos_blocks = 0usize;
2354:         let mut z_block_sum = 0.0f32;
2355:         let mut used_blocks = 0usize;
2356:         for b in 0..n_blocks {
2357:             if block_cnt[b] == 0 {
2358:                 continue;
2359:             }
2360:             let bm = block_sum[b] / block_cnt[b] as f32;
2361:             let bz = (bm / dir_block_sd).clamp(-4.8, 4.8);
2362:             if bm > 0.08 {
2363:                 pos_blocks += 1;
2364:             }
2365:             z_block_sum += bz;
2366:             used_blocks += 1;
2367:         }
2368:         if used_blocks < 2 || pos_blocks * 10 < used_blocks * 8 {
2369:             continue;
2370:         }
2371:         let verified_z = z_block_sum / (used_blocks as f32).sqrt();
2372:         if verified_z < cfg.min_verified_z {
2373:             continue;
2374:         }
2375:         // Require track centerline to sit on a clean positive transverse ridge above ±4.0 nm flanks
2376:         // (exact 7 nm strand valley — prevents neighbor cancellation inside 9-11 nm tight bundles!)
2377:         let (rc_min, ctrst_min, mean_ctrst_min) = if ev.neural_primary {
2378:             (0.18f32, 0.05f32, 0.08f32)
2379:         } else {
2380:             (0.18f32, 0.28f32, 0.38f32)
2381:         };
2382:         let mut ridge_ok = 0usize;
2383:         let mut ridge_tot = 0usize;
2384:         let mut contrast_sum = 0.0f32;
2385:         for w in (0..full.len()).step_by(2) {
2386:             let pt = full[w].0;
2387:             let p_prev = full[w.saturating_sub(1)].0;
2388:             let p_next = full[(w + 1).min(full.len() - 1)].0;
2389:             let td = [
2390:                 (p_next[0] - p_prev[0]) * ev.apix_nm[0],
2391:                 (p_next[1] - p_prev[1]) * ev.apix_nm[1],
2392:                 (p_next[2] - p_prev[2]) * ev.apix_nm[2],
2393:             ];
2394:             let tl = (td[0] * td[0] + td[1] * td[1] + td[2] * td[2]).sqrt().max(1e-5);
2395:             let (w1, _) = ortho_frame([td[0] / tl, td[1] / tl, td[2] / tl]);
2396:             let rc = sample_trilinear_m(&ev.ridge, ev.dims, pt[0], pt[1], pt[2]).unwrap_or(0.0);
2397:             let rp = sample_trilinear_m(
2398:                 &ev.ridge,
2399:                 ev.dims,
2400:                 pt[0] + 4.0 * w1[0] * inv_ax,
2401:                 pt[1] + 4.0 * w1[1] * inv_ay,
2402:                 pt[2] + 4.0 * w1[2] * inv_az,
2403:             )
2404:             .unwrap_or(0.0);
2405:             let rn = sample_trilinear_m(
2406:                 &ev.ridge,
2407:                 ev.dims,
2408:                 pt[0] - 4.0 * w1[0] * inv_ax,
2409:                 pt[1] - 4.0 * w1[1] * inv_ay,
2410:                 pt[2] - 4.0 * w1[2] * inv_az,
```

```rust
// autoseg/rods.rs:3040-3440
3040:         g.dims = n;
3041:         g.apix_a = apix_a;
3042:         g
3043:     } else {
3044:         FilamentGraph {
3045:             schema_version: 2,
3046:             lineage: EvidenceLineage::Canonical,
3047:             source_sha256: opts.source_sha256.clone(),
3048:             dims: n,
3049:             apix_a,
3050:             origin_a: opts.origin_a,
3051:             tracks: detected_tracks,
3052:             coarse_trunks,
3053:             parent_coverage,
3054:             bridges: Vec::new(),
3055:             junctions: Vec::new(),
3056:             merged_chains: Vec::new(),
3057:         }
3058:     };
3059: 
3060:     // Rasterize `SingleFilament` tracks + `VerifiedGap` bridges onto native mask (never double-counting UnresolvedBundle)
3061:     let has_new_geom = bin1_base_bin.is_some()
3062:         || graph.verified_bridges().next().is_some()
3063:         || graph.tracks.iter().any(|t| {
3064:             matches!(
3065:                 t.scale_origin,
3066:                 ScaleOrigin::CoarsePriorSplit | ScaleOrigin::FineResidual
3067:             )
3068:         });
3069:     let mask_full = if has_new_geom {
3070:         let mut m = rasterize_filament_graph(&graph, None, cfg.paint_r_nm, RasterProv::AllVerified);
3071:         // Ensure zero exclusion overlap
3072:         for i in 0..m.len() {
3073:             if exclude_mask[i] || mt_mask[i] {
3074:                 m[i] = false;
3075:             }
3076:         }
3077:         m
3078:     } else if ev.dims == n {
3079:         mask_w
3080:     } else {
3081:         upsample_mask(&mask_w, ev.dims, n)
3082:     };
3083: 
3084:     // Keep legacy `thin_polylines` synced with all `SingleFilament` tracks
3085:     let legacy_tracks: Vec<ThinFilamentTrack> = graph
3086:         .tracks
3087:         .iter()
3088:         .filter(|t| t.kind == TrackKind::SingleFilament)
3089:         .map(|t| ThinFilamentTrack {
3090:             id: t.id,
3091:             points_vox: t.points_vox.clone(),
3092:             length_nm: t.length_nm,
3093:             mean_score: t.mean_score,
3094:             verified_z: t.verified_z,
3095:         })
3096:         .collect();
3097:     // Ensure graph.dims & apix_a match native frame
3098:     graph.dims = n;
3099:     graph.apix_a = apix_a;
3100: 
3101:     (mask_full, legacy_tracks, det_tag, graph)
3102: }
3103: 
3104: /// Projects a boolean exclusion mask from `src_affine` onto `dst_affine` by exact physical
3105: /// nearest-voxel lookup (no extra coarse dilation that would swallow adjacent F-actin!).
3106: fn project_excl_mask_world(
3107:     src_mask: &[bool],
3108:     src_affine: &super::grid::VolumeAffine,
3109:     dst_affine: &super::grid::VolumeAffine,
3110: ) -> Vec<bool> {
3111:     let [dx, dy, dz] = dst_affine.dims;
3112:     let [sx, sy, sz] = src_affine.dims;
3113:     let map_axis = |dn: usize, d_orig: f32, d_sp: f32, s_orig: f32, s_sp: f32, sn: usize| -> Vec<Option<usize>> {
3114:         (0..dn)
3115:             .map(|i| {
3116:                 let w = d_orig as f64 + (i as f64 + 0.5) * d_sp as f64;
3117:                 let v = (w - s_orig as f64) / s_sp as f64 - 0.5;
3118:                 let r = v.round() as isize;
3119:                 if r >= 0 && r < sn as isize {
3120:                     Some(r as usize)
3121:                 } else {
3122:                     None
3123:                 }
3124:             })
3125:             .collect()
3126:     };
3127:     let mx = map_axis(dx, dst_affine.origin_a[0], dst_affine.spacing_a[0], src_affine.origin_a[0], src_affine.spacing_a[0], sx);
3128:     let my = map_axis(dy, dst_affine.origin_a[1], dst_affine.spacing_a[1], src_affine.origin_a[1], src_affine.spacing_a[1], sy);
3129:     let mz = map_axis(dz, dst_affine.origin_a[2], dst_affine.spacing_a[2], src_affine.origin_a[2], src_affine.spacing_a[2], sz);
3130:     let mut out = vec![false; dx * dy * dz];
3131:     out.par_chunks_mut(dx * dy).enumerate().for_each(|(z, plane)| {
3132:         let Some(sz_i) = mz[z] else { return };
3133:         let z_off = sz_i * sy;
3134:         for y in 0..dy {
3135:             let Some(sy_i) = my[y] else { continue };
3136:             let row_s = (z_off + sy_i) * sx;
3137:             let row_d = y * dx;
3138:             for x in 0..dx {
3139:                 if let Some(sx_i) = mx[x] {
3140:                     plane[row_d + x] = src_mask[row_s + sx_i];
3141:                 }
3142:             }
3143:         }
3144:     });
3145:     out
3146: }
3147: 
3148: fn standardize_pos_std_scale(raw: &[f32], bright_density: bool) -> Vec<f32> {
3149:     let (med, sd) = robust_median_mad(raw);
3150:     let sign = if bright_density { 1.0f32 } else { -1.0f32 };
3151:     let inv = 1.0 / sd.max(1e-6);
3152:     raw.par_iter()
3153:         .map(|&v| if v.is_finite() { sign * (v - med) * inv } else { 0.0 })
3154:         .collect()
3155: }
3156: 
3157: /// Estimates ideal voxel count at `11.5 Å/px` medium grid to decide whether XY tiling is needed
3158: /// so full-frame `1536×1536×320` bin2 tomograms NEVER silently degrade to `21 Å/px`.
3159: fn ideal_medium_grid_voxels(dims: [usize; 3], apix_a: [f32; 3]) -> usize {
3160:     let mean_px = (apix_a[0] + apix_a[1] + apix_a[2]) / 3.0;
3161:     if mean_px >= 11.5 {
3162:         return dims[0] * dims[1] * dims[2];
3163:     }
3164:     let s = (11.5 / mean_px).max(1.0) as f64;
3165:     let mx = ((dims[0] as f64 / s).round() as usize).max(1);
3166:     let my = ((dims[1] as f64 / s).round() as usize).max(1);
3167:     let mz = ((dims[2] as f64 / s).round() as usize).max(1);
3168:     mx.saturating_mul(my).saturating_mul(mz)
3169: }
3170: 
3171: /// Runs full-resolution (`11.5 Å/px` medium + `9.5 Å/px` fine) L1 Native + Guided Bundle Split
3172: /// across overlapping XY tiles (80 nm overlap) on large tomograms (`ideal > 42M` voxels, such as
3173: /// `1536×1536×320 @ 7.626 Å/px`), then stitches seam-crossing tracks and deduplicates overlaps.
3174: #[allow(clippy::too_many_arguments)]
3175: fn run_tiled_classical_l1(
3176:     l1_pos_std: &[f32],
3177:     l1_dims: [usize; 3],
3178:     l1_apix_a: [f32; 3],
3179:     l1_origin_nm: [f32; 3],
3180:     l1_excl: &[bool],
3181:     l1_mt: &[bool],
3182:     coarse_trunks: &[super::bridge::DetectedTrack],
3183:     run_guided_splits: bool,
3184:     cfg: &TraceConfig,
3185:     use_cfar: bool,
3186:     target_apix_nm: [f32; 3],
3187:     target_origin_nm: [f32; 3],
3188:     l1_source_tag: &str,
3189:     progress: &(dyn Fn(&str, usize, usize) + Sync),
3190: ) -> Vec<super::bridge::DetectedTrack> {
3191:     use super::bridge::{nm_to_vox, vox_to_nm, DetectedTrack, ScaleOrigin, TrackKind};
3192:     use super::pyramid::{
3193:         build_bundle_continuation_prior, extract_coarse_prior_splits,
3194:         stitch_and_dedup_tiled_tracks_world_nm,
3195:     };
3196: 
3197:     let [lx, ly, lz] = l1_dims;
3198:     let l1_apix_nm = [l1_apix_a[0] * 0.1, l1_apix_a[1] * 0.1, l1_apix_a[2] * 0.1];
3199:     let ideal_vox = ideal_medium_grid_voxels(l1_dims, l1_apix_a);
3200:     // Pick smallest XY grid `(ntx, nty)` so each tile's ideal 11.5 Å/px grid fits cleanly <= 36M vox
3201:     let n_tiles_xy = (((ideal_vox as f64) / 28_000_000.0).sqrt().ceil() as usize).clamp(2, 6);
3202:     let ov_x = ((80.0 / l1_apix_nm[0]).ceil() as usize).min(lx / 4);
3203:     let ov_y = ((80.0 / l1_apix_nm[1]).ceil() as usize).min(ly / 4);
3204: 
3205:     let tile_spans = |len: usize, nt: usize, ov: usize| -> Vec<(usize, usize)> {
3206:         let mut spans = Vec::with_capacity(nt);
3207:         for i in 0..nt {
3208:             let core0 = i * len / nt;
3209:             let core1 = (i + 1) * len / nt;
3210:             let t0 = core0.saturating_sub(if i > 0 { ov / 2 } else { 0 });
3211:             let t1 = (core1 + if i + 1 < nt { ov / 2 } else { 0 }).min(len);
3212:             spans.push((t0, t1));
3213:         }
3214:         spans
3215:     };
3216:     let x_spans = tile_spans(lx, n_tiles_xy, ov_x);
3217:     let y_spans = tile_spans(ly, n_tiles_xy, ov_y);
3218:     let total_tiles = x_spans.len() * y_spans.len();
3219: 
3220:     let mut all_tracks: Vec<DetectedTrack> = Vec::new();
3221:     let mut tile_idx = 0usize;
3222: 
3223:     for &(y0, y1) in &y_spans {
3224:         let ty = y1 - y0;
3225:         for &(x0, x1) in &x_spans {
3226:             tile_idx += 1;
3227:             let tx = x1 - x0;
3228:             progress("多尺度细丝检测：L1 (bin2) 高分辨分块追踪", tile_idx, total_tiles);
3229: 
3230:             let tlen = tx * ty * lz;
3231:             let mut t_vol = vec![0.0f32; tlen];
3232:             let mut t_excl = vec![false; tlen];
3233:             let mut t_mt = vec![false; tlen];
3234:             t_vol
3235:                 .par_chunks_mut(tx * ty)
3236:                 .zip(t_excl.par_chunks_mut(tx * ty))
3237:                 .zip(t_mt.par_chunks_mut(tx * ty))
3238:                 .enumerate()
3239:                 .for_each(|(z, ((vp, ep), mp))| {
3240:                     let s_plane = z * ly;
3241:                     for dy in 0..ty {
3242:                         let s_row = (s_plane + y0 + dy) * lx + x0;
3243:                         let d_row = dy * tx;
3244:                         vp[d_row..d_row + tx].copy_from_slice(&l1_pos_std[s_row..s_row + tx]);
3245:                         ep[d_row..d_row + tx].copy_from_slice(&l1_excl[s_row..s_row + tx]);
3246:                         mp[d_row..d_row + tx].copy_from_slice(&l1_mt[s_row..s_row + tx]);
3247:                     }
3248:                 });
3249: 
3250:             let t_origin_nm = [
3251:                 l1_origin_nm[0] + x0 as f32 * l1_apix_nm[0],
3252:                 l1_origin_nm[1] + y0 as f32 * l1_apix_nm[1],
3253:                 l1_origin_nm[2],
3254:             ];
3255:             let Some(ev_t) = build_classical_v5_evidence(&t_vol, [tx, ty, lz], l1_apix_a, &t_excl, &t_mt, use_cfar) else {
3256:                 continue;
3257:             };
3258:             drop(t_vol);
3259:             drop(t_excl);
3260:             drop(t_mt);
3261: 
3262:             let (_m_t, native_t) = trace_filament_polylines(&ev_t, cfg);
3263:             let to_det = |tr: &ThinFilamentTrack, origin: ScaleOrigin, disc: &str| -> DetectedTrack {
3264:                 let pts_nm: Vec<[f32; 3]> = tr
3265:                     .points_vox
3266:                     .iter()
3267:                     .map(|&p| vox_to_nm(p, ev_t.apix_nm, t_origin_nm))
3268:                     .collect();
3269:                 let pts_vox: Vec<[f32; 3]> = pts_nm
3270:                     .iter()
3271:                     .map(|&p| nm_to_vox(p, target_apix_nm, target_origin_nm))
3272:                     .collect();
3273:                 DetectedTrack {
3274:                     id: tr.id,
3275:                     kind: TrackKind::SingleFilament,
3276:                     scale_origin: origin,
3277:                     parent_trunk_id: None,
3278:                     points_vox: pts_vox,
3279:                     points_nm: pts_nm,
3280:                     length_nm: tr.length_nm,
3281:                     mean_score: tr.mean_score,
3282:                     verified_z: tr.verified_z,
3283:                     verified_on_bin: Some(2),
3284:                     level_source: Some(l1_source_tag.to_string()),
3285:                     discovery: Some(disc.to_string()),
3286:                     target_verified_z: None,
3287:                     trunk_replication_z: None,
3288:                 }
3289:             };
3290: 
3291:             let tile_native_det: Vec<DetectedTrack> = native_t
3292:                 .iter()
3293:                 .map(|tr| to_det(tr, ScaleOrigin::Native, "native"))
3294:                 .collect();
3295: 
3296:             if run_guided_splits && (!coarse_trunks.is_empty() || !tile_native_det.is_empty()) {
3297:                 let prior = build_bundle_continuation_prior(
3298:                     coarse_trunks,
3299:                     &tile_native_det,
3300:                     ev_t.dims,
3301:                     ev_t.apix_nm,
3302:                     t_origin_nm,
3303:                     &ev_t.excl,
3304:                     14.0,
3305:                     45.0,
3306:                 );
3307:                 let next_id = native_t.iter().map(|t| t.id).max().unwrap_or(0) + 1;
3308:                 let split_t = extract_coarse_prior_splits(&ev_t, &native_t, &prior, cfg, next_id);
3309:                 all_tracks.extend(tile_native_det);
3310:                 for st in &split_t {
3311:                     all_tracks.push(to_det(st, ScaleOrigin::CoarsePriorSplit, "guidedSplit"));
3312:                 }
3313:             } else {
3314:                 all_tracks.extend(tile_native_det);
3315:             }
3316:         }
3317:     }
3318: 
3319:     stitch_and_dedup_tiled_tracks_world_nm(all_tracks, target_apix_nm, target_origin_nm, 4.5)
3320: }
3321: 
3322: /// True Multi-Volume (`bin4 + bin2 + bin1`) cascading rod & thin-filament detector (`04_final_design.md §3.4`).
3323: /// Returns `(RodResult, dropped_trunks, coarse_level_demoted)`.
3324: #[allow(clippy::too_many_arguments)]
3325: pub fn detect_rods_multiscale(
3326:     stack: &super::scale_stack::ScaleStack,
3327:     target_med_sd: (f32, f32),
3328:     bright_density: bool,
3329:     verified_exclude_mask: &[bool],
3330:     want_mt: bool,
3331:     want_thin: bool,
3332:     opts: &ThinFilamentOpts,
3333:     progress: &(dyn Fn(&str, usize, usize) + Sync),
3334: ) -> anyhow::Result<(RodResult, usize, bool)> {
3335:     use super::bridge::{
3336:         link_filament_gaps, nm_to_vox, rasterize_filament_graph, vox_to_nm, BridgeConfig,
3337:         DetectedTrack, EvidenceLineage, FilamentGraph, RasterProv, ScaleOrigin, TrackKind,
3338:     };
3339:     use super::pyramid::{
3340:         audit_and_refine_l1_track_on_l2, box_bin_mask_any, box_bin_volume,
3341:         build_bundle_continuation_prior, build_coarse_prior_field, clip_tracks_to_target_fov,
3342:         cluster_guide_rois_nm, dedup_fine_tracks_world_nm, extract_coarse_prior_splits,
3343:         extract_fine_residual_splits, find_l1_subthreshold_candidate_boxes,
3344:         reconcile_parent_child_coverage, verify_level_replication,
3345:     };
3346:     use super::scale_stack::PhysicalSlot;
3347: 
3348:     let n = stack.target_affine.dims;
3349:     let total = n[0] * n[1] * n[2];
3350:     let apix_a = stack.target_affine.spacing_a;
3351:     let apix_nm = [apix_a[0] * 0.1, apix_a[1] * 0.1, apix_a[2] * 0.1];
3352:     let origin_nm = [
3353:         stack.target_affine.origin_a[0] * 0.1,
3354:         stack.target_affine.origin_a[1] * 0.1,
3355:         stack.target_affine.origin_a[2] * 0.1,
3356:     ];
3357:     let target_is_bin1 = stack.target_slot == Some(PhysicalSlot::Fine);
3358: 
3359:     // 1. Acquire L1 (`Mid`, ~7.6 Å) volume & affine:
3360:     //    - If target is bin1 & Mid External -> cropped true bin2 OctaWedge!
3361:     //    - If target is bin1 & Mid Synth    -> streamed box-bin of bin1 target!
3362:     //    - If target is bin2                -> target volume directly!
3363:     progress("多尺度细丝检测：加载中尺度 (bin2) 基础体", 0, 4);
3364:     let (l1_pos_std, l1_affine, l1_source_tag): (Vec<f32>, super::grid::VolumeAffine, &'static str) =
3365:         if target_is_bin1 {
3366:             if let Some(mid_reg) = stack.mid.external() {
3367:                 let (raw_m, aff_m) = mid_reg.read_target_overlap_box(&stack.target_affine, 20.0)?;
3368:                 (standardize_pos_std_scale(&raw_m, bright_density), aff_m, "external")
3369:             } else {
3370:                 let b = if stack.target_affine.mean_spacing_a() * 2.0 >= 6.5 { 2 } else { 4 };
3371:                 let (raw_b, bdims) = stack.target_source.box_bin_streamed(b)?;
3372:                 let b_sp = [apix_a[0] * b as f32, apix_a[1] * b as f32, apix_a[2] * b as f32];
3373:                 let b_aff = super::grid::VolumeAffine::new(bdims, b_sp, stack.target_affine.origin_a, true)?;
3374:                 (standardize_pos_std_scale(&raw_b, bright_density), b_aff, "synth")
3375:             }
3376:         } else {
3377:             let raw_t = stack.target_source.read_box_xyz([0, 0, 0], n)?;
3378:             (standardize_pos_std_scale(&raw_t, bright_density), stack.target_affine, "target")
3379:         };
3380: 
3381:     let l1_excl = if l1_affine.dims == n && l1_affine.origin_a == stack.target_affine.origin_a {
3382:         verified_exclude_mask.to_vec()
3383:     } else {
3384:         project_excl_mask_world(verified_exclude_mask, &stack.target_affine, &l1_affine)
3385:     };
3386: 
3387:     // Optional Microtubules / Tube Bundles (run on L1 ~7.6-15 Å grid -> fast & RAM-bounded!)
3388:     let mut mt_mask = vec![false; total];
3389:     let mut mt_count = 0usize;
3390:     let mut mt_lengths = Vec::new();
3391:     let mut lumen_checked = false;
3392:     let mut tb_mask = vec![false; total];
3393:     let mut tb_count = 0usize;
3394:     let mut l1_mt = vec![false; l1_pos_std.len()];
3395: 
3396:     if want_mt {
3397:         progress("多尺度细丝检测：微管/管状束检测", 1, 4);
3398:         let l1_raw_dark: Vec<f32> = l1_pos_std.par_iter().map(|&v| -v).collect();
3399:         let mt_sub = detect_rods(
3400:             &l1_raw_dark,
3401:             &l1_pos_std,
3402:             l1_affine.dims,
3403:             l1_affine.spacing_a,
3404:             true,
3405:             &l1_excl,
3406:             false,
3407:             progress,
3408:         );
3409:         l1_mt = mt_sub.microtubules_mask.clone();
3410:         mt_count = mt_sub.microtubules_count;
3411:         mt_lengths = mt_sub.microtubules_lengths_nm;
3412:         lumen_checked = mt_sub.lumen_checked;
3413:         tb_count = mt_sub.tube_bundles_count;
3414:         mt_mask = project_excl_mask_world(&mt_sub.microtubules_mask, &l1_affine, &stack.target_affine);
3415:         tb_mask = project_excl_mask_world(&mt_sub.tube_bundles_mask, &l1_affine, &stack.target_affine);
3416:     }
3417: 
3418:     if !want_thin {
3419:         return Ok((
3420:             RodResult {
3421:                 microtubules_mask: mt_mask,
3422:                 microtubules_count: mt_count,
3423:                 microtubules_lengths_nm: mt_lengths,
3424:                 lumen_checked,
3425:                 tube_bundles_mask: tb_mask,
3426:                 tube_bundles_count: tb_count,
3427:                 thin_filaments_mask: vec![false; total],
3428:                 thin_filaments_components: 0,
3429:                 thin_polylines: Vec::new(),
3430:                 thin_is_bundle: false,
3431:                 thin_detector: "none".into(),
3432:                 thin_graph: None,
3433:             },
3434:             0,
3435:             false,
3436:         ));
3437:     }
3438: 
3439:     let use_cfar = std::env::var("TMV_ROD_CFAR").ok().as_deref() == Some("1");
3440:     let mut cfg = TraceConfig::for_spacing(l1_affine.mean_spacing_a() < 11.5);
```

## B. `pyramid.rs`: Coherent Bundle Continuation Prior, Guided Splits, Tile Stitching & FOV Clipping

```rust
// autoseg/pyramid.rs:295-585
295:         curved_mask,
296:     }
297: }
298: 
299: /// Builds a unified coherent-bundle prior field combining:
300: /// 1. Verified `coarse_trunks` (`bin4` bundle trunks, radial envelope `env_radius_nm`), AND
301: /// 2. Strong verified `native_tracks` (`verified_z >= 7.0`, `length_nm >= 85 nm`), including a
302: ///    membrane-bounded axial continuation cone (`+axial_ext_nm` past both endpoints along tangent `u`,
303: ///    halting immediately upon touching `excl` so bundles NEVER cross membranes into empty ice!).
304: ///
305: /// Works uniformly on ANY tightly-packed cryo-ET filament bundle (microvilli, filopodia, stress fibers,
306: /// axonemes) and stays strictly empty on pure noise (`0` native tracks, `0` coarse trunks -> 0 FP).
307: #[allow(clippy::too_many_arguments)]
308: pub fn build_bundle_continuation_prior(
309:     coarse_trunks: &[DetectedTrack],
310:     strong_native_tracks: &[DetectedTrack],
311:     fine_dims: [usize; 3],
312:     fine_apix_nm: [f32; 3],
313:     origin_nm: [f32; 3],
314:     excl_mask: &[bool],
315:     env_radius_nm: f32,
316:     axial_ext_nm: f32,
317: ) -> CoarsePriorField {
318:     let [nx, ny, nz] = fine_dims;
319:     let total = nx * ny * nz;
320:     let mut env_mask = vec![false; total];
321:     let mut dir_field = vec![[0.0f32; 3]; total];
322:     let mut curved_mask = vec![false; total];
323:     let mut best_d2 = vec![f32::INFINITY; total];
324: 
325:     let rx = (env_radius_nm / fine_apix_nm[0]).ceil() as isize;
326:     let ry = (env_radius_nm / fine_apix_nm[1]).ceil() as isize;
327:     let rz = (env_radius_nm / fine_apix_nm[2]).ceil() as isize;
328:     let r2_max = env_radius_nm * env_radius_nm;
329: 
330:     let mut stamp_point = |p_nm: [f32; 3], t: [f32; 3], is_curved: bool, r_lim2: f32| {
331:         let vox = nm_to_vox(p_nm, fine_apix_nm, origin_nm);
332:         let cx = vox[0].round() as isize;
333:         let cy = vox[1].round() as isize;
334:         let cz = vox[2].round() as isize;
335:         for dz in -rz..=rz {
336:             let zz = cz + dz;
337:             if zz < 0 || zz >= nz as isize { continue; }
338:             let dz_nm = (zz as f32 - vox[2]) * fine_apix_nm[2];
339:             for dy in -ry..=ry {
340:                 let yy = cy + dy;
341:                 if yy < 0 || yy >= ny as isize { continue; }
342:                 let dy_nm = (yy as f32 - vox[1]) * fine_apix_nm[1];
343:                 for dx in -rx..=rx {
344:                     let xx = cx + dx;
345:                     if xx < 0 || xx >= nx as isize { continue; }
346:                     let dx_nm = (xx as f32 - vox[0]) * fine_apix_nm[0];
347:                     let d2 = dx_nm * dx_nm + dy_nm * dy_nm + dz_nm * dz_nm;
348:                     if d2 <= r_lim2 {
349:                         let idx = (zz as usize * ny + yy as usize) * nx + xx as usize;
350:                         if d2 < best_d2[idx] {
351:                             best_d2[idx] = d2;
352:                             env_mask[idx] = true;
353:                             dir_field[idx] = t;
354:                             curved_mask[idx] = is_curved;
355:                         }
356:                     }
357:                 }
358:             }
359:         }
360:     };
361: 
362:     let stamp_track_body = |tr: &DetectedTrack, stamp: &mut dyn FnMut([f32; 3], [f32; 3], bool, f32)| {
363:         let (pts, tans, _s) = resample_polyline_nm(&tr.points_nm, 3.0);
364:         if pts.len() < 2 {
365:             return;
366:         }
367:         for i in 0..pts.len() {
368:             let t_prev = tans[i.saturating_sub(4)];
369:             let t_next = tans[(i + 4).min(tans.len() - 1)];
370:             let d_ang = dot3(t_prev, t_next).abs().clamp(0.0, 1.0).acos();
371:             let span_nm = ((i + 4).min(tans.len() - 1) - i.saturating_sub(4)) as f32 * 3.0;
372:             let kappa = if span_nm > 1.0 { d_ang / span_nm } else { 0.0 };
373:             let is_curved = kappa * 18.0 > 0.30;
374:             stamp(pts[i], tans[i], is_curved, r2_max);
375:         }
376:     };
377: 
378:     for tr in coarse_trunks {
379:         stamp_track_body(tr, &mut stamp_point);
380:     }
381: 
382:     let ext_r_nm = (env_radius_nm * 0.85).min(12.0);
383:     let ext_r2 = ext_r_nm * ext_r_nm;
384:     for tr in strong_native_tracks {
385:         if tr.kind != TrackKind::SingleFilament || tr.verified_z < 7.0 || tr.length_nm < 85.0 {
386:             continue;
387:         }
388:         stamp_track_body(tr, &mut stamp_point);
389: 
390:         // Membrane-bounded axial continuation cone past both endpoints along local tangent!
391:         if axial_ext_nm > 3.0 {
392:             let (pts, _tans, _) = resample_polyline_nm(&tr.points_nm, 3.0);
393:             if pts.len() >= 4 {
394:                 // Outward tangents averaged over last ~15 nm for stability
395:                 let k_avg = 5.min(pts.len() - 1);
396:                 let d_start = sub3(pts[0], pts[k_avg]);
397:                 let d_end = sub3(pts[pts.len() - 1], pts[pts.len() - 1 - k_avg]);
398:                 for (p0, dir_raw) in [(pts[0], d_start), (pts[pts.len() - 1], d_end)] {
399:                     let dl = norm3(dir_raw);
400:                     if dl < 1e-4 { continue; }
401:                     let u = [dir_raw[0] / dl, dir_raw[1] / dl, dir_raw[2] / dl];
402:                     let n_steps = (axial_ext_nm / 3.0).floor() as usize;
403:                     for s in 1..=n_steps {
404:                         let dist = s as f32 * 3.0;
405:                         let q_nm = [p0[0] + dist * u[0], p0[1] + dist * u[1], p0[2] + dist * u[2]];
406:                         let qv = nm_to_vox(q_nm, fine_apix_nm, origin_nm);
407:                         let qx = qv[0].round() as isize;
408:                         let qy = qv[1].round() as isize;
409:                         let qz = qv[2].round() as isize;
410:                         if qx < 0 || qx >= nx as isize || qy < 0 || qy >= ny as isize || qz < 0 || qz >= nz as isize {
411:                             break;
412:                         }
413:                         let qidx = (qz as usize * ny + qy as usize) * nx + qx as usize;
414:                         // Hard stop at membrane/MT wall: never extend a bundle into extracellular ice!
415:                         if excl_mask.get(qidx).copied().unwrap_or(false) {
416:                             break;
417:                         }
418:                         stamp_point(q_nm, u, false, ext_r2);
419:                     }
420:                 }
421:             }
422:         }
423:     }
424: 
425:     CoarsePriorField {
426:         env_mask,
427:         dir_field,
428:         curved_mask,
429:     }
430: }
431: 
432: /// Runs the Bonferroni-calibrated guided bundle-split pass inside `Env_L0` along `Dir_L0`,
433: /// returning ONLY genuinely new split strands (`ScaleOrigin::CoarsePriorSplit`) separated from
434: /// existing `Native` strands by `>= 4.6 nm` transverse clearance and independently verified on the
435: /// fine-resolution `verify_filt`!
436: ///
437: /// Crucially:
438: /// - Does NOT suppress or alter the full-136° `Native` pass (so 70° Arp2/3 branches & crossers survive 100%).
439: /// - Can be directly tested with a Transplanted-`Env_L0` Null (real `CoarsePriorField` overlaid on `null42`)
440: ///   to prove 0 phantom split tracks!
441: pub fn extract_coarse_prior_splits(
442:     fine_ev: &FilamentEvidenceField,
443:     native_tracks_ev_grid: &[ThinFilamentTrack],
444:     prior: &CoarsePriorField,
445:     base_cfg: &TraceConfig,
446:     next_track_id: u32,
447: ) -> Vec<ThinFilamentTrack> {
448:     extract_guided_splits_with_params(
449:         fine_ev,
450:         native_tracks_ev_grid,
451:         prior,
452:         base_cfg,
453:         next_track_id,
454:         4.6,
455:         0.85,
456:         4.10,
457:         0.85,
458:         5.55,
459:     )
460: }
461: 
462: /// Level-2 (`bin2 -> bin1`) high-frequency residual split pass inside `Env_L1` along `Dir_L1`:
463: /// masks out already-detected L1 tracks with a tight `4.5 nm` exclusion tube and accepts ONLY
464: /// genuinely new high-frequency strands (`ScaleOrigin::FineResidual`) independently verified on
465: /// the native `bin1` disjoint-block `verify_filt` with conservative Bonferroni floors (`z_seed >= 4.10`,
466: /// `min_verified_z >= 5.50`).
467: pub fn extract_fine_residual_splits(
468:     bin1_ev: &FilamentEvidenceField,
469:     l1_tracks_ev_grid: &[ThinFilamentTrack],
470:     prior_l1: &CoarsePriorField,
471:     base_cfg: &TraceConfig,
472:     next_track_id: u32,
473: ) -> Vec<ThinFilamentTrack> {
474:     extract_guided_splits_with_params(
475:         bin1_ev,
476:         l1_tracks_ev_grid,
477:         prior_l1,
478:         base_cfg,
479:         next_track_id,
480:         4.5,
481:         0.80,
482:         4.10,
483:         0.85,
484:         5.50,
485:     )
486: }
487: 
488: #[allow(clippy::too_many_arguments)]
489: fn extract_guided_splits_with_params(
490:     fine_ev: &FilamentEvidenceField,
491:     existing_tracks_ev_grid: &[ThinFilamentTrack],
492:     prior: &CoarsePriorField,
493:     base_cfg: &TraceConfig,
494:     next_track_id: u32,
495:     sep_r_nm: f32,
496:     dz_seed: f32,
497:     min_z_seed: f32,
498:     dz_ver: f32,
499:     min_ver_z: f32,
500: ) -> Vec<ThinFilamentTrack> {
501:     let total = fine_ev.dims[0] * fine_ev.dims[1] * fine_ev.dims[2];
502:     if !prior.env_mask.iter().any(|&b| b) {
503:         return Vec::new();
504:     }
505: 
506:     // Build exclusion mask masking out existing tracks to enforce clean transverse separation
507:     let mut split_excl = fine_ev.excl.clone();
508:     let [nx, ny, nz] = fine_ev.dims;
509:     let inv_ax = 1.0 / fine_ev.apix_nm[0];
510:     let inv_ay = 1.0 / fine_ev.apix_nm[1];
511:     let inv_az = 1.0 / fine_ev.apix_nm[2];
512:     let sep_r = sep_r_nm;
513:     let sep_r2 = sep_r * sep_r;
514:     let rx = (sep_r * inv_ax).ceil() as isize;
515:     let ry = (sep_r * inv_ay).ceil() as isize;
516:     let rz = (sep_r * inv_az).ceil() as isize;
517: 
518:     for tr in existing_tracks_ev_grid {
519:         for &pt in &tr.points_vox {
520:             let cx = pt[0].round() as isize;
521:             let cy = pt[1].round() as isize;
522:             let cz = pt[2].round() as isize;
523:             for dz in -rz..=rz {
524:                 let zz = cz + dz;
525:                 if zz < 0 || zz >= nz as isize { continue; }
526:                 let dz_nm = (zz as f32 - pt[2]) * fine_ev.apix_nm[2];
527:                 for dy in -ry..=ry {
528:                     let yy = cy + dy;
529:                     if yy < 0 || yy >= ny as isize { continue; }
530:                     let dy_nm = (yy as f32 - pt[1]) * fine_ev.apix_nm[1];
531:                     for dx in -rx..=rx {
532:                         let xx = cx + dx;
533:                         if xx < 0 || xx >= nx as isize { continue; }
534:                         let dx_nm = (xx as f32 - pt[0]) * fine_ev.apix_nm[0];
535:                         if dx_nm * dx_nm + dy_nm * dy_nm + dz_nm * dz_nm <= sep_r2 {
536:                             split_excl[(zz as usize * ny + yy as usize) * nx + xx as usize] = true;
537:                         }
538:                     }
539:                 }
540:             }
541:         }
542:     }
543: 
544:     // Build cone-gated evidence field inside `Env`:
545:     // Only voxels inside `env_mask` whose fine orientation aligns with `Dir` within ±18°
546:     // (or ±35° where curved) retain score; outside `env_mask` score = 0 so tracing stays inside bundle!
547:     let cos18 = 18.0f32.to_radians().cos();
548:     let cos35 = 35.0f32.to_radians().cos();
549:     let mut split_score = vec![0.0f32; total];
550:     let mut split_dir1 = vec![[0.0f32; 3]; total];
551:     split_score
552:         .par_iter_mut()
553:         .zip(split_dir1.par_iter_mut())
554:         .enumerate()
555:         .for_each(|(i, (sc_out, d_out))| {
556:             if !prior.env_mask[i] || split_excl[i] {
557:                 return;
558:             }
559:             let p_dir = prior.dir_field[i];
560:             let min_cos = if prior.curved_mask[i] { cos35 } else { cos18 };
561:             let d1 = fine_ev.dir1[i];
562:             let d2 = fine_ev.dir2[i];
563:             if dot3(d1, p_dir).abs() >= min_cos {
564:                 *sc_out = fine_ev.score[i];
565:                 *d_out = d1;
566:             } else if norm3(d2) > 0.5 && dot3(d2, p_dir).abs() >= min_cos {
567:                 *sc_out = fine_ev.score[i] * 0.92;
568:                 *d_out = d2;
569:             }
570:         });
571: 
572:     let split_ev = FilamentEvidenceField {
573:         dims: fine_ev.dims,
574:         apix_nm: fine_ev.apix_nm,
575:         score: split_score,
576:         ridge: fine_ev.ridge.clone(),
577:         dir1: split_dir1,
578:         dir2: vec![[0.0; 3]; total],
579:         verify_filt: fine_ev.verify_filt.clone(),
580:         verify_block_sd: fine_ev.verify_block_sd,
581:         verify_dir_sds: fine_ev.verify_dir_sds.clone(),
582:         neural_primary: fine_ev.neural_primary,
583:         excl: split_excl,
584:     };
585: 
```

```rust
// autoseg/pyramid.rs:1045-1250
1045:     }
1046:     tracks.sort_by(|a, b| b.verified_z.total_cmp(&a.verified_z));
1047:     let mut kept: Vec<(DetectedTrack, Vec<[f32; 3]>, Vec<[f32; 3]>)> = Vec::new();
1048:     for tr in tracks {
1049:         let (pts, tans, _) = resample_polyline_nm(&tr.points_nm, 4.0);
1050:         if pts.len() < 2 {
1051:             continue;
1052:         }
1053:         let mut dup = false;
1054:         for (_, k_pts, k_tans) in &kept {
1055:             let mut hit = 0usize;
1056:             for i in 0..pts.len() {
1057:                 let p = pts[i];
1058:                 let t = tans[i];
1059:                 for j in 0..k_pts.len() {
1060:                     if dot3(t, k_tans[j]).abs() < 0.85 {
1061:                         continue;
1062:                     }
1063:                     let d = norm3(sub3(p, k_pts[j]));
1064:                     if d <= sep_r_nm {
1065:                         hit += 1;
1066:                         break;
1067:                     }
1068:                 }
1069:             }
1070:             if hit * 2 >= pts.len() {
1071:                 dup = true;
1072:                 break;
1073:             }
1074:         }
1075:         if !dup {
1076:             kept.push((tr, pts, tans));
1077:         }
1078:     }
1079:     kept.into_iter().map(|(t, _, _)| t).collect()
1080: }
1081: 
1082: /// Stitches collinear overlapping `SingleFilament` tracks produced across overlapping XY tiles
1083: /// (eliminating tile-seam breaks on long 200-400 nm filaments) and deduplicates overlap duplicates
1084: /// at `sep_r_nm` transverse clearance in world nm coordinates.
1085: pub fn stitch_and_dedup_tiled_tracks_world_nm(
1086:     mut tracks: Vec<DetectedTrack>,
1087:     target_apix_nm: [f32; 3],
1088:     target_origin_nm: [f32; 3],
1089:     sep_r_nm: f32,
1090: ) -> Vec<DetectedTrack> {
1091:     if tracks.len() <= 1 {
1092:         return tracks;
1093:     }
1094:     tracks.sort_by(|a, b| {
1095:         b.length_nm
1096:             .total_cmp(&a.length_nm)
1097:             .then_with(|| b.verified_z.total_cmp(&a.verified_z))
1098:     });
1099: 
1100:     // Helper: unit chord direction of a polyline
1101:     let chord_dir = |pts: &[[f32; 3]]| -> Option<[f32; 3]> {
1102:         if pts.len() < 2 {
1103:             return None;
1104:         }
1105:         let d = sub3(*pts.last().unwrap(), pts[0]);
1106:         let l = norm3(d);
1107:         if l < 1e-4 { None } else { Some([d[0] / l, d[1] / l, d[2] / l]) }
1108:     };
1109: 
1110:     let mut active = tracks;
1111:     for _pass in 0..3 {
1112:         let mut merged_any = false;
1113:         let mut used = vec![false; active.len()];
1114:         let mut next: Vec<DetectedTrack> = Vec::with_capacity(active.len());
1115: 
1116:         for i in 0..active.len() {
1117:             if used[i] {
1118:                 continue;
1119:             }
1120:             used[i] = true;
1121:             let mut base = active[i].clone();
1122:             if base.kind != TrackKind::SingleFilament || base.points_nm.len() < 2 {
1123:                 next.push(base);
1124:                 continue;
1125:             }
1126:             let Some(mut u_a) = chord_dir(&base.points_nm) else {
1127:                 next.push(base);
1128:                 continue;
1129:             };
1130:             for j in (i + 1)..active.len() {
1131:                 if used[j] || active[j].kind != TrackKind::SingleFilament {
1132:                     continue;
1133:                 }
1134:                 let cand = &active[j];
1135:                 let Some(u_b) = chord_dir(&cand.points_nm) else {
1136:                     continue;
1137:                 };
1138:                 let align = dot3(u_a, u_b);
1139:                 if align.abs() < 0.92 {
1140:                     continue;
1141:                 }
1142:                 // Orient cand along base
1143:                 let b_pts: Vec<[f32; 3]> = if align >= 0.0 {
1144:                     cand.points_nm.clone()
1145:                 } else {
1146:                     cand.points_nm.iter().rev().copied().collect()
1147:                 };
1148:                 // Quick bounding-box reject
1149:                 let mut a_min = [f32::INFINITY; 3];
1150:                 let mut a_max = [f32::NEG_INFINITY; 3];
1151:                 for &p in &base.points_nm {
1152:                     for k in 0..3 { a_min[k] = a_min[k].min(p[k]); a_max[k] = a_max[k].max(p[k]); }
1153:                 }
1154:                 let mut b_min = [f32::INFINITY; 3];
1155:                 let mut b_max = [f32::NEG_INFINITY; 3];
1156:                 for &p in &b_pts {
1157:                     for k in 0..3 { b_min[k] = b_min[k].min(p[k]); b_max[k] = b_max[k].max(p[k]); }
1158:                 }
1159:                 if (0..3).any(|k| b_max[k] + sep_r_nm < a_min[k] || b_min[k] - sep_r_nm > a_max[k]) {
1160:                     continue;
1161:                 }
1162:                 // Compute longitudinal projection `s` along `u_a` anchored at `base[0]`
1163:                 let p0 = base.points_nm[0];
1164:                 let a_s0 = 0.0f32;
1165:                 let a_s1 = dot3(sub3(*base.points_nm.last().unwrap(), p0), u_a);
1166:                 let mut hit_cnt = 0usize;
1167:                 for &bp in &b_pts {
1168:                     let mut min_d = f32::INFINITY;
1169:                     for &ap in &base.points_nm {
1170:                         let d = norm3(sub3(bp, ap));
1171:                         if d < min_d { min_d = d; }
1172:                     }
1173:                     if min_d <= sep_r_nm {
1174:                         hit_cnt += 1;
1175:                     }
1176:                 }
1177:                 let b_s0 = dot3(sub3(b_pts[0], p0), u_a);
1178:                 let b_s1 = dot3(sub3(*b_pts.last().unwrap(), p0), u_a);
1179:                 let ov_nm = (a_s1.min(b_s1) - a_s0.max(b_s0)).max(0.0);
1180:                 // Must share >= 16 nm or >= 35% of B points within `sep_r_nm`
1181:                 if hit_cnt < 3 || (ov_nm < 16.0 && hit_cnt * 100 < b_pts.len() * 35) {
1182:                     continue;
1183:                 }
1184:                 // Check if B extends beyond base start or end by >= 10 nm
1185:                 let mut combined = base.points_nm.clone();
1186:                 let mut extended = false;
1187:                 if b_s0 < a_s0 - 10.0 {
1188:                     let prefix: Vec<[f32; 3]> = b_pts
1189:                         .iter()
1190:                         .copied()
1191:                         .filter(|&p| dot3(sub3(p, p0), u_a) < a_s0 - 1.5)
1192:                         .collect();
1193:                     if !prefix.is_empty() {
1194:                         let mut new_pts = prefix;
1195:                         new_pts.extend(combined);
1196:                         combined = new_pts;
1197:                         extended = true;
1198:                     }
1199:                 }
1200:                 if b_s1 > a_s1 + 10.0 {
1201:                     let suffix: Vec<[f32; 3]> = b_pts
1202:                         .iter()
1203:                         .copied()
1204:                         .filter(|&p| dot3(sub3(p, p0), u_a) > a_s1 + 1.5)
1205:                         .collect();
1206:                     if !suffix.is_empty() {
1207:                         combined.extend(suffix);
1208:                         extended = true;
1209:                     }
1210:                 }
1211:                 used[j] = true;
1212:                 if extended {
1213:                     let len_nm: f32 = combined.windows(2).map(|w| norm3(sub3(w[1], w[0]))).sum();
1214:                     base.points_vox = combined
1215:                         .iter()
1216:                         .map(|&p| nm_to_vox(p, target_apix_nm, target_origin_nm))
1217:                         .collect();
1218:                     base.points_nm = combined;
1219:                     base.length_nm = len_nm;
1220:                     base.verified_z = base.verified_z.max(cand.verified_z);
1221:                     base.mean_score = base.mean_score.max(cand.mean_score);
1222:                     if let Some(un) = chord_dir(&base.points_nm) {
1223:                         u_a = un;
1224:                     }
1225:                     merged_any = true;
1226:                 }
1227:             }
1228:             next.push(base);
1229:         }
1230:         active = next;
1231:         if !merged_any {
1232:             break;
1233:         }
1234:     }
1235: 
1236:     let mut clean = dedup_fine_tracks_world_nm(active, sep_r_nm);
1237:     clean.sort_by(|a, b| {
1238:         b.length_nm
1239:             .total_cmp(&a.length_nm)
1240:             .then_with(|| b.verified_z.total_cmp(&a.verified_z))
1241:     });
1242:     for (idx, tr) in clean.iter_mut().enumerate() {
1243:         tr.id = (idx + 1) as u32;
1244:     }
1245:     clean
1246: }
1247: 
1248: /// Audits an `L1 (bin2)` `SingleFilament` directly on an overlapping `L2 (bin1)` evidence ROI
1249: /// (`target_verified_z` via disjoint 24 nm blocks) and applies a smooth 20 nm-windowed transverse
1250: /// ridge snap (`<= 1.5 nm` max shift, keeping original coordinates if ridge SNR drops; `CR-14`).
```

```rust
// autoseg/pyramid.rs:1450-1590
1450:             }
1451:         }
1452:     }
1453: 
1454:     // Collect unclaimed strong sub-threshold peaks (strided by 4 vox for speed)
1455:     let mut peaks: Vec<(f32, [f32; 3])> = Vec::new();
1456:     for z in (2..mz.saturating_sub(2)).step_by(3) {
1457:         for y in (2..my.saturating_sub(2)).step_by(3) {
1458:             for x in (2..mx.saturating_sub(2)).step_by(3) {
1459:                 let i = (z * my + y) * mx + x;
1460:                 if claimed[i] || ev_l1.excl[i] {
1461:                     continue;
1462:                 }
1463:                 let s = ev_l1.score[i];
1464:                 if s >= lo_z && s < z_seed {
1465:                     let p_nm = super::bridge::vox_to_nm([x as f32, y as f32, z as f32], ev_l1.apix_nm, l1_origin_nm);
1466:                     peaks.push((s, p_nm));
1467:                 }
1468:             }
1469:         }
1470:     }
1471:     if peaks.is_empty() {
1472:         return Vec::new();
1473:     }
1474:     peaks.sort_by(|a, b| b.0.total_cmp(&a.0));
1475: 
1476:     let half_xy_nm = 38.0f32;
1477:     let half_z_nm = 22.0f32;
1478:     let mut chosen_centers: Vec<[f32; 3]> = Vec::new();
1479:     let mut out = Vec::new();
1480:     let mut used_vox = 0usize;
1481: 
1482:     for (_s, c_nm) in peaks {
1483:         if out.len() >= max_boxes || used_vox >= max_total_vox {
1484:             break;
1485:         }
1486:         if chosen_centers.iter().any(|&q| norm3(sub3(c_nm, q)) < 55.0) {
1487:             continue;
1488:         }
1489:         let cv = nm_to_vox(c_nm, target_apix_nm, target_origin_nm);
1490:         if cv[0] < 0.0
1491:             || cv[1] < 0.0
1492:             || cv[2] < 0.0
1493:             || cv[0] >= target_dims[0] as f32
1494:             || cv[1] >= target_dims[1] as f32
1495:             || cv[2] >= target_dims[2] as f32
1496:         {
1497:             continue;
1498:         }
1499:         let hx = (half_xy_nm / target_apix_nm[0]).ceil() as isize;
1500:         let hy = (half_xy_nm / target_apix_nm[1]).ceil() as isize;
1501:         let hz = (half_z_nm / target_apix_nm[2]).ceil() as isize;
1502:         let x0 = (cv[0].round() as isize - hx).clamp(0, target_dims[0] as isize - 1) as usize;
1503:         let y0 = (cv[1].round() as isize - hy).clamp(0, target_dims[1] as isize - 1) as usize;
1504:         let z0 = (cv[2].round() as isize - hz).clamp(0, target_dims[2] as isize - 1) as usize;
1505:         let x1 = (cv[0].round() as isize + hx + 1).clamp(x0 as isize + 1, target_dims[0] as isize) as usize;
1506:         let y1 = (cv[1].round() as isize + hy + 1).clamp(y0 as isize + 1, target_dims[1] as isize) as usize;
1507:         let z1 = (cv[2].round() as isize + hz + 1).clamp(z0 as isize + 1, target_dims[2] as isize) as usize;
1508:         let dims = [x1 - x0, y1 - y0, z1 - z0];
1509:         let vox = dims[0] * dims[1] * dims[2];
1510:         if dims[0] < 32 || dims[1] < 32 || dims[2] < 12 || used_vox + vox > max_total_vox {
1511:             continue;
1512:         }
1513:         chosen_centers.push(c_nm);
1514:         out.push(([x0, y0, z0], dims));
1515:         used_vox += vox;
1516:     }
1517:     out
1518: }
1519: 
1520: /// 3D Liang-Barsky segment-AABB clip against `[lo, hi]`, returning `Some((q0, q1))` when intersecting.
1521: fn clip_segment_aabb(
1522:     p0: [f32; 3],
1523:     p1: [f32; 3],
1524:     lo: [f32; 3],
1525:     hi: [f32; 3],
1526: ) -> Option<([f32; 3], [f32; 3])> {
1527:     let mut t0 = 0.0f32;
1528:     let mut t1 = 1.0f32;
1529:     for k in 0..3 {
1530:         let d = p1[k] - p0[k];
1531:         if d.abs() < 1e-8 {
1532:             if p0[k] < lo[k] || p0[k] > hi[k] {
1533:                 return None;
1534:             }
1535:         } else {
1536:             let inv = 1.0 / d;
1537:             let mut a = (lo[k] - p0[k]) * inv;
1538:             let mut b = (hi[k] - p0[k]) * inv;
1539:             if a > b {
1540:                 std::mem::swap(&mut a, &mut b);
1541:             }
1542:             t0 = t0.max(a);
1543:             t1 = t1.min(b);
1544:             if t0 > t1 {
1545:                 return None;
1546:             }
1547:         }
1548:     }
1549:     let q0 = [
1550:         (p0[0] + t0 * (p1[0] - p0[0])).clamp(lo[0], hi[0]),
1551:         (p0[1] + t0 * (p1[1] - p0[1])).clamp(lo[1], hi[1]),
1552:         (p0[2] + t0 * (p1[2] - p0[2])).clamp(lo[2], hi[2]),
1553:     ];
1554:     let q1 = [
1555:         (p0[0] + t1 * (p1[0] - p0[0])).clamp(lo[0], hi[0]),
1556:         (p0[1] + t1 * (p1[1] - p0[1])).clamp(lo[1], hi[1]),
1557:         (p0[2] + t1 * (p1[2] - p0[2])).clamp(lo[2], hi[2]),
1558:     ];
1559:     Some((q0, q1))
1560: }
1561: 
1562: /// Clips polylines traced on halo-padded external coarse/mid volumes strictly to the target volume
1563: /// FOV `[0, target_dims - 1]`. Tracks already completely in-bounds are returned bit-for-bit unchanged;
1564: /// boundary-crossing tracks are geometrically clipped at the exact box faces and retained when their
1565: /// in-FOV arc length is `>= min_len_nm`, while halo-only tracks outside the target ROI are discarded.
1566: pub fn clip_tracks_to_target_fov(
1567:     tracks: Vec<DetectedTrack>,
1568:     target_dims: [usize; 3],
1569:     target_apix_nm: [f32; 3],
1570:     target_origin_nm: [f32; 3],
1571:     min_len_nm: f32,
1572: ) -> Vec<DetectedTrack> {
1573:     if target_dims[0] < 2 || target_dims[1] < 2 || target_dims[2] < 2 {
1574:         return Vec::new();
1575:     }
1576:     let lo = [0.0f32; 3];
1577:     let hi = [
1578:         (target_dims[0] - 1) as f32,
1579:         (target_dims[1] - 1) as f32,
1580:         (target_dims[2] - 1) as f32,
1581:     ];
1582:     let in_box = |p: [f32; 3]| {
1583:         p[0] >= lo[0]
1584:             && p[1] >= lo[1]
1585:             && p[2] >= lo[2]
1586:             && p[0] <= hi[0]
1587:             && p[1] <= hi[1]
1588:             && p[2] <= hi[2]
1589:     };
1590: 
```

## C. `sheets.rs` & `register.rs`: Multi-Scale Membrane Fusion & Registration Gate Contracts

```rust
// autoseg/sheets.rs:495-625
495:                 let l_coarse_w: Option<Vec<f32>> = if let Some(c_reg) = stack.coarse.external() {
496:                     let (mut sub_v, sub_aff) =
497:                         c_reg.read_target_overlap_box(&stack.target_affine, 32.0)?;
498:                     if bright_density {
499:                         sub_v.par_iter_mut().for_each(|v| {
500:                             *v = if v.is_finite() { -*v } else { 0.0 };
501:                         });
502:                     }
503:                     let (l_c, c_dims, _c_apix, _st_c) = crate::membrane::infer_logits_on_grid(
504:                         dev,
505:                         &net,
506:                         &sub_v,
507:                         sub_aff.dims,
508:                         sub_aff.mean_spacing_a(),
509:                         coarse_pass,
510:                         Some(cancel),
511:                         &mut |p| progress("多尺度膜检测：bin4 OctaWedge 推理", p.done, p.total),
512:                     )?;
513:                     drop(sub_v);
514:                     let c_sp = [
515:                         sub_aff.spacing_a[0] * (sub_aff.dims[0] as f32 / c_dims[0] as f32),
516:                         sub_aff.spacing_a[1] * (sub_aff.dims[1] as f32 / c_dims[1] as f32),
517:                         sub_aff.spacing_a[2] * (sub_aff.dims[2] as f32 / c_dims[2] as f32),
518:                     ];
519:                     let c_aff = super::grid::VolumeAffine::new(c_dims, c_sp, sub_aff.origin_a, true)?;
520:                     Some(crate::membrane::resample_logits_world(&l_c, &c_aff, &w_affine))
521:                 } else {
522:                     None
523:                 };
524: 
525:                 Ok((tag, l_tgt_w, l_mid_w, l_coarse_w))
526:             });
527: 
528:             match run_res {
529:                 Ok(((det_tag, l_tgt_w, l_mid_w, l_coarse_w), _backend)) => {
530:                     // Per-layer sanity check (`frac in [0.0003, 0.35]`): drop flooded or empty layers
531:                     let sane = |v: &[f32]| -> bool {
532:                         let pos = v.par_iter().filter(|&&x| x > 0.0).count();
533:                         let fr = pos as f32 / v.len().max(1) as f32;
534:                         (0.0003..=0.35).contains(&fr)
535:                     };
536:                     let l_tgt_ok = sane(&l_tgt_w);
537:                     let l_mid_ok = l_mid_w.as_deref().is_some_and(sane);
538:                     let l_coarse_ok = l_coarse_w.as_deref().is_some_and(sane);
539: 
540:                     // Target-anchored Hessian sheetness check on `W` (blocks pure-noise target hallucination!)
541:                     let mut w_pos_std = stack.target_source.resample_box_streamed(w_dims)?;
542:                     let sign = if bright_density { 1.0f32 } else { -1.0f32 };
543:                     let (t_med, t_sd) = target_med_sd;
544:                     w_pos_std.par_iter_mut().for_each(|x| {
545:                         *x = if x.is_finite() { sign * (*x - t_med) / t_sd.max(1e-6) } else { 0.0 };
546:                     });
547:                     let (sh_w, _) = compute_sheetness_field(&w_pos_std, w_dims, w_spacing_a, &[2.5, 4.0]);
548:                     drop(w_pos_std);
549:                     let (sh_med, _) = robust_pos(&sh_w);
550: 
551:                     let (l1_arg, l2_arg) = if target_is_bin1 {
552:                         (
553:                             l_tgt_ok.then_some(l_tgt_w.as_slice()),
554:                             l_mid_ok.then_some(l_mid_w.as_deref().unwrap()),
555:                         )
556:                     } else {
557:                         (None, l_tgt_ok.then_some(l_tgt_w.as_slice()))
558:                     };
559:                     let l4_arg = l_coarse_ok.then_some(l_coarse_w.as_deref().unwrap());
560: 
561:                     if l1_arg.is_some() || l2_arg.is_some() {
562:                         progress("多尺度膜检测：10 Å 网格脊面融合与 Z-cap 闭合", 0, 1);
563:                         let fused_grid = crate::membrane::fuse_multiscale_membrane_logits(
564:                             l1_arg,
565:                             l2_arg,
566:                             l4_arg,
567:                             w_dims,
568:                             w_apix_mean,
569:                         );
570:                         // Verify target sheetness enrichment on verified positives (`prov in {1,2,3}`)
571:                         let mut p_sum = 0.0f64;
572:                         let mut p_cnt = 0usize;
573:                         for i in 0..fused_grid.mask_w.len() {
574:                             if fused_grid.mask_w[i]
575:                                 && fused_grid.prov_w[i] != crate::membrane::MEM_PROV_COARSE_ONLY
576:                             {
577:                                 p_sum += sh_w[i] as f64;
578:                                 p_cnt += 1;
579:                             }
580:                         }
581:                         let ratio = if p_cnt > 0 && sh_med > 1e-9 {
582:                             ((p_sum / p_cnt as f64) as f32) / sh_med
583:                         } else {
584:                             0.0
585:                         };
586:                         let w_fg = fused_grid.mask_w.iter().filter(|&&b| b).count();
587:                         let w_frac = w_fg as f32 / fused_grid.mask_w.len().max(1) as f32;
588:                         if (0.0003..=0.35).contains(&w_frac) && ratio >= 1.05 {
589:                             progress("多尺度膜检测：目标分辨率窄带收边", 0, 1);
590:                             let (full_mask, full_prov) = crate::membrane::refine_membrane_to_target_grid(
591:                                 &fused_grid,
592:                                 &stack.target_source,
593:                                 apix_a,
594:                                 bright_density,
595:                                 target_med_sd,
596:                             )?;
597:                             let fg = full_mask.iter().filter(|&&b| b).count();
598:                             let co_vox = full_prov
599:                                 .par_iter()
600:                                 .filter(|&&p| p == crate::membrane::MEM_PROV_COARSE_ONLY)
601:                                 .count();
602:                             return Ok(SheetResult {
603:                                 mask: full_mask,
604:                                 prov: Some(full_prov),
605:                                 coarse_only_voxels: co_vox,
606:                                 detector: format!("{det_tag}-multiscale"),
607:                                 components: fused_grid.components,
608:                                 fraction: fg as f32 / (n[0] * n[1] * n[2]).max(1) as f32,
609:                                 sheetness_ratio: ratio,
610:                                 warnings,
611:                             });
612:                         }
613:                         warnings.push(format!(
614:                             "{det_tag}-multiscale target credibility gate fallback (frac={w_frac:.4}, sheetness_ratio={ratio:.2}); switched to 3D Hessian sheetness"
615:                         ));
616:                     }
617:                 }
618:                 Err(e) => {
619:                     warnings.push(format!(
620:                         "Multi-volume neural membrane inference failed ({e:#}); fell back to 3D Hessian sheetness"
621:                     ));
622:                 }
623:             }
624:         }
625:     }
```

```rust
// autoseg/register.rs:1-140
1: //! Physical multi-volume registration, blind sub-ROI Valid Linear ZNCC search,
2: //! and mandatory `G1–G6` Anti-Transplanted-Prior safety firewall (`04_final_design.md §3.2`).
3: //!
4: //! `resolve_and_register` is the ONLY constructor of [`RegisteredLevel`].
5: 
6: use std::collections::BTreeMap;
7: use std::path::{Path, PathBuf};
8: use std::sync::Arc;
9: 
10: use anyhow::{bail, Context, Result};
11: use rayon::prelude::*;
12: 
13: use crate::fft::Fft;
14: 
15: use super::grid::VolumeAffine;
16: use super::scale_space::{gauss3_aniso, robust_median_mad};
17: use super::scale_stack::{
18:     aligned_companion_affine, discover_tomo_json_candidates, fast_file_fingerprint,
19:     find_matching_manifest, AlignmentGateReport, CandidateCompanion, ExportLevelStatus, GeomSource,
20:     LevelSource, PhysicalSlot, PyramidVolumeOpts, RegisteredLevel, RejectedCompanionRecord,
21:     ScaleStack, SlabSource, SynthReason,
22: };
23: 
24: // ── 3D FFT helpers (powered by existing radix-2 crate::fft::Fft) ─────────────
25: 
26: fn fft3d_inplace(re: &mut [f32], im: &mut [f32], dims: [usize; 3], inverse: bool) {
27:     let [nx, ny, nz] = dims;
28:     assert!(nx.is_power_of_two() && ny.is_power_of_two() && nz.is_power_of_two());
29:     if inverse {
30:         im.par_iter_mut().for_each(|v| *v = -*v);
31:     }
32:     // Pass X
33:     let fx = Fft::new(nx);
34:     re.par_chunks_mut(nx)
35:         .zip(im.par_chunks_mut(nx))
36:         .for_each(|(r, i)| fx.run(r, i));
37:     // Pass Y
38:     let fy = Fft::new(ny);
39:     let plane = nx * ny;
40:     re.par_chunks_mut(plane)
41:         .zip(im.par_chunks_mut(plane))
42:         .for_each(|(rp, ip)| {
43:             let mut tr = vec![0.0f32; ny];
44:             let mut ti = vec![0.0f32; ny];
45:             for x in 0..nx {
46:                 for y in 0..ny {
47:                     tr[y] = rp[y * nx + x];
48:                     ti[y] = ip[y * nx + x];
49:                 }
50:                 fy.run(&mut tr, &mut ti);
51:                 for y in 0..ny {
52:                     rp[y * nx + x] = tr[y];
53:                     ip[y * nx + x] = ti[y];
54:                 }
55:             }
56:         });
57:     // Pass Z
58:     let fz = Fft::new(nz);
59:     let mut z_cols_r = vec![0.0f32; plane * nz];
60:     let mut z_cols_i = vec![0.0f32; plane * nz];
61:     z_cols_r
62:         .par_chunks_mut(nz)
63:         .zip(z_cols_i.par_chunks_mut(nz))
64:         .enumerate()
65:         .for_each(|(p_idx, (cr, ci))| {
66:             for z in 0..nz {
67:                 cr[z] = re[z * plane + p_idx];
68:                 ci[z] = im[z * plane + p_idx];
69:             }
70:             fz.run(cr, ci);
71:         });
72:     re.par_chunks_mut(plane)
73:         .zip(im.par_chunks_mut(plane))
74:         .enumerate()
75:         .for_each(|(z, (rp, ip))| {
76:             for p_idx in 0..plane {
77:                 rp[p_idx] = z_cols_r[p_idx * nz + z];
78:                 ip[p_idx] = z_cols_i[p_idx * nz + z];
79:             }
80:         });
81:     if inverse {
82:         let inv_n = 1.0f32 / (nx * ny * nz) as f32;
83:         re.par_iter_mut().for_each(|v| *v *= inv_n);
84:         im.par_iter_mut().for_each(|v| *v = -(*v) * inv_n);
85:     }
86: }
87: 
88: #[inline]
89: fn splitmix64(state: &mut u64) -> u64 {
90:     *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
91:     let mut z = *state;
92:     z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
93:     z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
94:     z ^ (z >> 31)
95: }
96: 
97: /// Generates a deterministic 3D phase-randomized surrogate preserving the exact 3D power
98: /// spectrum of `vol` while destroying all spatial phase alignment (immune to periodic microvilli!).
99: fn phase_randomize_3d(vol: &[f32], dims: [usize; 3], seed: u64) -> Vec<f32> {
100:     let [nx, ny, nz] = dims;
101:     let px = nx.next_power_of_two().max(8);
102:     let py = ny.next_power_of_two().max(8);
103:     let pz = nz.next_power_of_two().max(8);
104:     let pdims = [px, py, pz];
105:     let plen = px * py * pz;
106:     let mut re = vec![0.0f32; plen];
107:     let mut im = vec![0.0f32; plen];
108:     let mean = vol.iter().map(|&v| v as f64).sum::<f64>() / vol.len().max(1) as f64;
109:     for z in 0..nz {
110:         for y in 0..ny {
111:             let src = (z * ny + y) * nx;
112:             let dst = (z * py + y) * px;
113:             for x in 0..nx {
114:                 re[dst + x] = (vol[src + x] as f64 - mean) as f32;
115:             }
116:         }
117:     }
118:     fft3d_inplace(&mut re, &mut im, pdims, false);
119: 
120:     // Randomize phases while preserving Hermitian conjugate symmetry so IFFT is purely real!
121:     let mut rng = seed ^ 0xA5A5_5A5A_1234_5678;
122:     let two_pi = std::f32::consts::TAU;
123:     for z in 0..pz {
124:         let cz = (pz - z) % pz;
125:         for y in 0..py {
126:             let cy = (py - y) % py;
127:             for x in 0..px {
128:                 let cx = (px - x) % px;
129:                 let i = (z * py + y) * px + x;
130:                 let j = (cz * py + cy) * px + cx;
131:                 if i > j {
132:                     continue;
133:                 }
134:                 let mag = (re[i] * re[i] + im[i] * im[i]).sqrt();
135:                 if i == j {
136:                     // Self-conjugate Nyquist/DC bin: real-only random sign (keep DC = 0)
137:                     if i == 0 {
138:                         re[i] = 0.0;
139:                         im[i] = 0.0;
140:                     } else {
```