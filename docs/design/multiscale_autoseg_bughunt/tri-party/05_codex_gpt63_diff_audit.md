# V3 closure audit

**The patch is not ready to ship.** I found three remaining blockers, including a reproducible covariance failure and two execution paths that violate the closure contract.

The saved 5,223-line patch matches `git diff HEAD -- src-tauri/src/autoseg` exactly, SHA-1 `61ddfd34919a668faaa0790b363a815836069fc8`. Review is against HEAD `b7c0104`.

Static audit and independent numerical counterexamples only. No files changed, Cargo tests executed, or real-data benchmarks rerun.

## BLOCKER

| ID | Finding | Evidence |
|---|---|---|
| **C2** | **The new covariance taper can produce negative variance.** For a 64³ PSD supported at ±(2,0,0), 1.15 nm voxels and the actual 16 X-direction taps, I calculated untapered variance `0.017776`, implemented cosine-tapered variance **`−0.053790`**, and specified Bartlett-tapered variance `0.035459`. The implementation silently floors the invalid result. This breaks analytical null calibration. | `rods.rs:84–95,1523–1546,1716–1735` |
| **C5** | **Full-frame memory budget remains violated by construction.** The 1536²×320 synthetic L0 proxy becomes 645²×134 after capping, then pads to 1024²×256. Four simultaneous float FFT buffers alone require **4 GiB**. Separately, the 4×3 interior guided tile has 49,767,536 fine voxels. Original evidence, prior, cloned split evidence and tracer buffers require approximately **5.23 GB** of live allocations before global masks. Actual RSS remains unmeasured. | `rods.rs:579–580,1003–1009,1640–1643,2722–2725,3926–3938,4307–4318`; `pyramid.rs:320–323,641–653` |
| **C6** | **Tiled multiscale bin1 still silently skips bridging and Stage 4b.** `stream_target_tiled_l1` excludes bin1 and MT-enabled runs. Only that flag creates the bridge fallback. All tiled L1 paths leave `ev_l1_opt=None`, yielding empty candidate boxes and empty bridges. Tiled bin2 with MT also loses bridging. | `rods.rs:4062–4065,4292,4335,4350–4355,4474,4635–4649,4793–4825` |

## MAJOR

| ID | Finding | Evidence |
|---|---|---|
| **C3** | Partial-tap variance remains approximate. `sqrt(7/cnt)` ignores which tap disappeared. Block covariance assumes six uniformly spaced taps, while actual verification averages variable numbers of traced points. Negative correlations are discarded and positive correlations capped. L2 even accepts a single surviving point as a complete block. | `rods.rs:163–205,2649–2653,2923–2968`; `pyramid.rs:1541–1569` |
| **C3/C5** | Whitening calibration differs from the closure. Smoothing is `[0.15,0.70,0.15]`, and `s_eff_blk` uses `max(raw,smoothed)`, injecting neighboring spectral power. L1 `FloorOnly` recomputes tile-local PSD and fine-ridge MAD. Tile calibration can still drift. | `rods.rs:688–713,777–786,894–992,1203,2129–2131` |
| **C2/C11** | L2 `ReplacePsd` mixes coordinate systems. At 5.5 Å with a 400³ ROI, the 28M cap produces a 303³ grid at 7.26 Å. Integer offsets calculated on that grid index the global approximately 6 Å covariance lattice directly. Directional SD is evaluated at incorrect physical distances. | `rods.rs:2256,2332–2344,1533`; `scale_space.rs:284–298` |
| **C4/C9** | **Thin walls can still disappear.** World projection uses nearest-neighbor before conservative pooling. Aligned 2× projection samples `2i+1`, losing every even-indexed one-voxel wall. Additionally, four fixed tracer subdivisions give 1.042 vox/sample on 0.6 nm L2. Starting at `x=10.47` samples `[12,13,14,15]`, skipping wall `x=11`. | `rods.rs:2810–2825,3692–3719,4116,4262` |
| **C7** | **Seam stitching deletes legitimate extensions.** Collinear distinct-tile tracks spanning 0–160 and 80–200 nm have 22/31 matching B samples. The ≥55% duplicate branch discards B before endpoint-extension checks, losing 40 nm. The existing seam test only exercises 40 nm overlap. | `pyramid.rs:1349–1360,2380–2391` |
| **C8** | Enlarged Stage 4b boxes silently disable interior discovery at valid 2 Å spacing. A 521×521×361 candidate requires **97,990,201 voxels**, exceeding the entire 64M budget even for the first candidate. | `pyramid.rs:1749–1750,1772–1784`; `rods.rs:4644–4645` |
| **C10** | Smoothed shifts outside `in_bounds` are appended without exclusion validation. Neighboring valid shifts can move an uninspected boundary point. | `pyramid.rs:1628–1669` |
| **C12** | In-memory fractional resampling is correct, but disk-backed `SlabSource` retains integer partitions. `[0,1,0]` resampled 3→2 produces `[0,½]` on disk versus `[⅓,⅓]` in memory. This affects target sheetness. | `scale_stack.rs:349–356,371–395`; `sheets.rs:539,636` |
| **C13** | Component traversal includes `CoarseOnly` voxels while excluding them only from the mean. A coarse-only connection can join strong and weak verified components, allowing the original enrichment leak to survive. | `sheets.rs:707–736`; `membrane/mod.rs:2297–2301` |

**Additional FP risk:** The patch also lowers transverse contrast thresholds, guided verification thresholds, separation radii and minimum guided arc length. These changes expand acceptance independently of the requested calibration fixes. The zero-FP guarantee needs renewed validation.

`rods.rs:1972,1987,2530,2544,2977`; `pyramid.rs:512–516,538–542,659–663`.

## MINOR

- **C14 — incorrect provenance.** Both L1 paths classify 11 Å as bin4 using a 10.5 Å cutoff. The canonical `PhysicalSlot` defines it as bin2 through 11.5 Å. `rods.rs:3817,4431`; `scale_stack.rs:35–53`.
- **Regression coverage incomplete.** The requested direct autocovariance invariance test is absent. The bundle test accepts `Native` or `CoarsePriorSplit` for the middle strand, so it cannot establish successful `FineResidual` discovery. `rods.rs:4918–5032`; `pyramid.rs:2170–2215`; closure spec `04_final_bughunt_closure.md:34–39`.

## VERIFIED_CLEAN

These specific changes are correctly implemented at source level.

| ID | Verified behavior | Evidence |
|---|---|---|
| C1 | Optional companions selected lazily, eliminating the eager `unwrap()` panic. | `sheets.rs:548–556,664–670` |
| C2 | Full-bin normalized IFFT3 replaces Fourier subsampling. | `rods.rs:59–75,543–613` |
| C3 | Fine-grid recentering uses `fine_dog` independently of `verify_fine`. | `rods.rs:2225–2237` |
| C4 | Axial wall checks, radial line-of-sight checks and hard guided-envelope confinement are present. | `pyramid.rs:363–384,436–475,602–611` |
| C5/C6 | Independent XY tiling, streamed target reads and clustered single-file L2 processing are reachable. | `rods.rs:3413–3444,3753–3781,4372–4406` |
| C7/C8 | Length-first dedup, tile-ID guards, Stage 4b existing-track masking and final L1 dedup are present. | `pyramid.rs:1117–1146,1293–1296`; `rods.rs:4677–4712,4733–4734` |
| C9/C12 | Conservative local box-OR, fractional overlap resampling and affine spacing comparison are implemented. | `scale_space.rs:112–230`; `rods.rs:4110–4116` |
| C10/C11 | Current-ROI snap gate, once-only refinement, length recomputation and separate vertical SD are wired. | `pyramid.rs:1576–1578,1671–1680`; `rods.rs:1960,2520,4618–4628` |
| C14 | Positive finite overrides, final block-start preservation, hybrid directional SD/autocovariance and lazy vesicle indexing are correct. | `rods.rs:36–44,874–891`; `filament_net.rs:679–698,727–731`; `mod.rs:919,1062–1066` |

No additional deterministic panic or out-of-bounds access was established on the inspected valid-input paths.

**Verdict: FIX_FIRST**