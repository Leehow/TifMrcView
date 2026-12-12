//! Membrane segmentation for tomograms (Pro), modelled on MemBrain-seg, the
//! segmentation part of MemBrain v2 (Lamm et al., bioRxiv 2024), written here
//! from the paper, its documentation and the layout of its checkpoints; no
//! code or weights are taken from it.
//!
//! As there: the tomogram is standardised; native-grid patches are Fourier
//! rescaled to the 10 Å network scale. A
//! residual 3D U-Net (instance norm, deep supervision) scores every
//! voxel in overlapping 160³ windows weighted by a Gaussian, the scores of
//! eight mirrored copies are averaged (test-time augmentation), and voxels with a
//! positive score are membrane. Small specks are removed and the result is
//! kept on the tomogram's own grid.
//!
//! The network is the published MemBrain-seg model (`dynunet`), from a
//! checkpoint the user downloads from its authors: the weights carry no
//! licence, so the app does not ship them. The user picks the file once and
//! it is remembered. Our own network (`net`), trained by
//! `examples/membrane_train.rs` on the MemBrain-seg training patches
//! (Zenodo 15089686, CC BY 4.0) with heavy augmentation (`augment`), loads
//! the same way from its .safetensors file. Nothing else is chosen: the
//! pixel size comes from the file.

pub mod augment;
pub mod dynunet;
pub mod net;
pub mod nifti;
mod rescale;
pub mod vesicles;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use burn::tensor::{Device, Tensor, TensorData};
use burn_store::{ModuleSnapshot, SafetensorsStore};
use rayon::prelude::*;
use serde::Serialize;

pub use dynunet::DynUNet;
pub use net::{MemNet, NetConfig};

/// Voxel size the network works at (Å).
pub const PIXEL_A: f32 = 10.0;
/// Sliding window side for inference (voxels at `PIXEL_A`).
pub const WINDOW: usize = 160;
/// Membrane patches smaller than this (nm³) are dropped.
pub const MIN_NM3: f32 = 2000.0;

/// Where the user gets the MemBrain-seg models (the README lists the
/// download links of each version).
pub const MODEL_PAGE: &str = "https://github.com/teamtomo/membrain-seg";
/// Material the result is written to.
pub const MATERIAL: &str = "膜";
pub const COLOR: [u8; 3] = [255, 196, 0];

/// Set to stop a running segmentation.
pub static CANCEL: AtomicBool = AtomicBool::new(false);

fn check_cancel_with(extra: Option<&AtomicBool>) -> Result<()> {
    if CANCEL.load(Ordering::SeqCst) || extra.is_some_and(|c| c.load(Ordering::SeqCst)) {
        bail!("已取消");
    }
    Ok(())
}

/// The file that remembers which model the user picked.
fn choice_file() -> Option<PathBuf> {
    Some(crate::plugins::paths::user_dir()?.parent()?.join("models").join("membrane-model.txt"))
}

/// The model file to use for 3D membrane segmentation.
/// Priority:
/// 1. Explicit env override `TMV_MEMBRANE_MODEL` or `TMV_SEGNET_M_MODEL`
/// 2. Built-in / installed Apache-2.0 `tmv-seg-m-v1.safetensors` (zero external MemBrain dependency!)
/// 3. Optional user-picked checkpoint saved in `models/membrane-model.txt`
pub fn model_path() -> Option<PathBuf> {
    for env_key in ["TMV_MEMBRANE_MODEL", "TMV_SEGNET_M_MODEL"] {
        if let Some(p) = std::env::var_os(env_key).map(PathBuf::from).filter(|p| p.is_file()) {
            return Some(p);
        }
    }
    if let Some(dir) = crate::plugins::paths::user_dir().and_then(|d| d.parent().map(Path::to_path_buf)) {
        let own = dir.join("models").join("tmv-seg-m-v1.safetensors");
        if own.is_file() {
            return Some(own);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            for rel in ["models/tmv-seg-m-v1.safetensors", "../Resources/models/tmv-seg-m-v1.safetensors"] {
                let p = parent.join(rel);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }
    let p = PathBuf::from(std::fs::read_to_string(choice_file()?).ok()?.trim());
    p.is_file().then_some(p)
}

/// Remembers `path` as the model after checking that it loads.
pub fn choose(path: &Path, dev: &Device) -> Result<()> {
    load(path, dev)?;
    let f = choice_file().ok_or_else(|| anyhow!("找不到存放设置的文件夹"))?;
    std::fs::create_dir_all(f.parent().unwrap())?;
    std::fs::write(f, path.to_string_lossy().as_bytes())?;
    Ok(())
}

/// A loaded membrane network.
pub enum Model {
    /// Native TifMrcView Pro Apache-2.0 custom-op fused 3D U-Net (`TmvSegNetM`, 5.44M params, 10.4 MB fp16).
    TmvSegM(crate::autoseg::segnet::TmvSegNetM),
    /// The published MemBrain-seg model (optional external user checkpoint).
    MemBrain(DynUNet),
    /// Legacy Burn MemNet.
    Own(MemNet),
}

impl Model {
    pub fn align(&self) -> usize {
        match self {
            Model::TmvSegM(n) => n.align(),
            Model::MemBrain(n) => n.align(),
            Model::Own(n) => n.align(),
        }
    }

    /// Native sliding-window cube side for this architecture (128 for TmvSegNetM, 160 for MemBrain/Own).
    pub fn window(&self) -> usize {
        match self {
            Model::TmvSegM(_) => 128,
            Model::MemBrain(_) | Model::Own(_) => WINDOW,
        }
    }

    /// Provenance tag reported in manifests & UI.
    pub fn tag(&self) -> &'static str {
        match self {
            Model::TmvSegM(_) => "tmvseg-m",
            Model::MemBrain(_) => "membrain",
            Model::Own(_) => "tmv-own",
        }
    }

    /// Whether the network takes volumes as [x, y, z] (MemBrain-seg reads
    /// tomograms that way; its kernels are not symmetric, the missing wedge
    /// being along z) rather than our [z, y, x].
    pub fn xyz(&self) -> bool {
        matches!(self, Model::MemBrain(_))
    }

    /// Logits for [n, 1, …] in the network's axis order (`xyz`).
    pub fn forward(&self, x: Tensor<5>) -> Tensor<5> {
        match self {
            Model::TmvSegM(n) => n.forward(x),
            Model::MemBrain(n) => n.forward(x),
            Model::Own(n) => n.forward(x),
        }
    }
}

fn read_safetensors_header(path: &Path) -> Result<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)?;
    let n = u64::from_le_bytes(len).min(16 << 20) as usize;
    let mut head = vec![0u8; n];
    f.read_exact(&mut head)?;
    Ok(String::from_utf8_lossy(&head).into_owned())
}

/// Whether a safetensors file stores half-precision weights (the published
/// model does, to halve the download).
fn is_half(path: &Path) -> Result<bool> {
    Ok(read_safetensors_header(path)?.contains("\"F16\""))
}

/// Loads our Apache-2.0 `TmvSegNetM` (`.safetensors`), legacy `MemNet` (`.safetensors`),
/// or an optional user-supplied MemBrain-seg checkpoint (`.ckpt`/`.pt`/`.pth`).
pub fn load(path: &Path, dev: &Device) -> Result<Model> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "ckpt" | "pt" | "pth" => Ok(Model::MemBrain(dynunet::load(path, dev)?)),
        "safetensors" => {
            let header = read_safetensors_header(path)?;
            if header.contains("\"down.0.c1.weight\"") {
                Ok(Model::TmvSegM(load_segnet_m(path, &header, dev)?))
            } else {
                Ok(Model::Own(load_own(path, dev)?))
            }
        }
        _ => bail!("膜分割模型应是 .safetensors（内置 TmvSegNet-M）或 .ckpt 文件"),
    }
}

/// Loads native Apache-2.0 `TmvSegNetM` weights (auto-detecting Batch/Instance/None norm, heads, and fp16).
pub fn load_segnet_m(path: &Path, header: &str, dev: &Device) -> Result<crate::autoseg::segnet::TmvSegNetM> {
    use crate::autoseg::segnet::{SegNetMConfig, SegNormKind, TmvSegNetM};
    let norm = if header.contains("\"down.0.n1.bn.gamma\"") {
        SegNormKind::Batch
    } else if header.contains("\"down.0.n1.inorm.gamma\"") {
        SegNormKind::Instance
    } else {
        SegNormKind::None
    };
    let mut heads = 1usize;
    for h in 1..4 {
        if header.contains(&format!("\"heads.{h}.weight\"")) {
            heads = h + 1;
        }
    }
    let mut cfg = SegNetMConfig::compact_with_norm(norm, 1);
    cfg.heads = heads;
    let mut net = TmvSegNetM::new(&cfg, dev);
    let mut store = SafetensorsStore::from_file(path);
    if header.contains("\"F16\"") {
        store = store.with_from_adapter(burn_store::HalfPrecisionAdapter::new());
    }
    let r = net.load_from(&mut store).map_err(|e| anyhow!("读取 TmvSegNet-M 膜分割模型失败：{e:?}"))?;
    if !r.missing.is_empty() {
        bail!("TmvSegNet-M 模型不完整（缺 {} 个参数）", r.missing.len());
    }
    Ok(net)
}

/// Loads weights saved by `save` (single or half precision).
pub fn load_own(path: &Path, dev: &Device) -> Result<MemNet> {
    let mut net = MemNet::new(&NetConfig::default(), dev);
    let mut store = SafetensorsStore::from_file(path);
    if is_half(path)? {
        store = store.with_from_adapter(burn_store::HalfPrecisionAdapter::new());
    }
    let r = net.load_from(&mut store).map_err(|e| anyhow!("读取膜分割模型失败：{e:?}"))?;
    if !r.missing.is_empty() {
        bail!("膜分割模型不完整（缺 {} 个参数）", r.missing.len());
    }
    Ok(net)
}

/// Saves the weights, as half precision with `half` (for publishing).
pub fn save(net: &MemNet, path: &Path, half: bool) -> Result<()> {
    let mut store = SafetensorsStore::from_file(path).overwrite(true);
    if half {
        store = store.with_to_adapter(burn_store::HalfPrecisionAdapter::new());
    }
    net.save_into(&mut store).map_err(|e| anyhow!("保存模型失败：{e:?}"))
}

// ---- Resampling ----

/// Trilinear resampling of a volume (X fastest) from `n` to `m` voxels,
/// voxel centres aligned; low-passed first when shrinking.
pub fn resample(v: &[f32], n: [usize; 3], m: [usize; 3]) -> Vec<f32> {
    resample_linear(v, n, m, true)
}

fn resample_linear(v: &[f32], n: [usize; 3], m: [usize; 3], antialias: bool) -> Vec<f32> {
    if n == m {
        return v.to_vec();
    }
    let f: [f32; 3] = std::array::from_fn(|a| n[a] as f32 / m[a] as f32);
    let sigma = f.iter().cloned().fold(0f32, f32::max);
    let src;
    let v = if antialias && sigma > 1.2 {
        // σ ≈ 0.4 × the shrink factor keeps aliasing down.
        src = crate::wedge::smooth(&crate::wedge::Vol { n, v: v.to_vec().into() }, 0.4 * sigma).v.into_vec();
        &src[..]
    } else {
        v
    };
    let axis = |a: usize| -> Vec<(usize, usize, f32)> {
        (0..m[a])
            .map(|i| {
                let s = ((i as f32 + 0.5) * f[a] - 0.5).clamp(0.0, (n[a] - 1) as f32);
                let i0 = s.floor() as usize;
                let i1 = (i0 + 1).min(n[a] - 1);
                (i0, i1, s - i0 as f32)
            })
            .collect()
    };
    let (ax, ay, az) = (axis(0), axis(1), axis(2));
    let mut out = vec![0f32; m[0] * m[1] * m[2]];
    out.par_chunks_mut(m[0] * m[1]).enumerate().for_each(|(z, plane)| {
        let (z0, z1, tz) = az[z];
        for (y, row) in plane.chunks_mut(m[0]).enumerate() {
            let (y0, y1, ty) = ay[y];
            let at = |x: usize, y: usize, z: usize| v[(z * n[1] + y) * n[0] + x];
            for (x, o) in row.iter_mut().enumerate() {
                let (x0, x1, tx) = ax[x];
                let l = |x| {
                    let a = at(x, y0, z0) * (1.0 - ty) + at(x, y1, z0) * ty;
                    let b = at(x, y0, z1) * (1.0 - ty) + at(x, y1, z1) * ty;
                    a * (1.0 - tz) + b * tz
                };
                *o = l(x0) * (1.0 - tx) + l(x1) * tx;
            }
        }
    });
    out
}

/// Grid size at `PIXEL_A` for `n` voxels of `pixel_a` Å.
pub fn grid_at(n: [usize; 3], pixel_a: f32) -> [usize; 3] {
    std::array::from_fn(|a| ((n[a] as f32 * pixel_a / PIXEL_A).round() as usize).max(1))
}

// ---- Inference ----

/// Mirror sets for test-time augmentation, in the order they are used.
/// (Mirrored axes x, y, z.)
const FLIPS: [[bool; 3]; 8] = [
    [false, false, false],
    [true, false, false],
    [false, true, false],
    [false, false, true],
    [true, true, false],
    [true, false, true],
    [false, true, true],
    [true, true, true],
];

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Progress {
    pub done: usize,
    pub total: usize,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Stats {
    /// Mirrored copies averaged.
    pub copies: usize,
    /// Why fewer copies were averaged than set out for, when the GPU
    /// failed after at least one whole copy: what the finished copies gave
    /// is the result (each is a whole segmentation; more only steady it),
    /// not hours of work thrown away.
    pub cut_short: Option<String>,
    pub windows: usize,
    /// Grid the network saw.
    pub grid: [usize; 3],
    pub ms: f64,
}

/// How thoroughly `score` goes over the volume.
#[derive(Clone, Copy, Debug)]
pub enum Pass {
    /// Windows overlapping by about a third (about 30% fewer), as many
    /// mirrored copies beyond the first as fit in this many seconds (at most
    /// eight in all). Faster, but fewer copies agree noticeably less with
    /// MemBrain-seg (two copies: Dice 0.95), so only for comparisons.
    Budget(f64),
    /// As MemBrain-seg's own `segment`: windows overlapping by half (placed
    /// as MONAI's sliding window does), all eight copies. The app's: on a
    /// 512 × 512 × 128 tomogram (36 windows) every voxel's score was within
    /// 1e-4 of MemBrain-seg 0.0.10 in single precision, no voxel decided
    /// differently.
    Official,
    /// As `Official`, with this many of the eight mirrored copies (1 to
    /// 8): the same windows on the same grid, an eighth of the time per
    /// copy left out.
    Copies(usize),
}

/// Starts of windows of `side` covering `n`, overlapping by about a third;
/// negative when the side is shorter than a window (centred, the rest
/// zeros, as in MemBrain-seg).
fn starts(n: usize, side: usize) -> Vec<isize> {
    if n <= side {
        return vec![-(((side - n) / 2) as isize)];
    }
    let k = (n - side).div_ceil(side * 2 / 3) + 1;
    (0..k).map(|i| ((n - side) as f64 * i as f64 / (k - 1) as f64).round() as isize).collect()
}

/// Starts as MONAI's sliding window (overlap ½) places them.
fn starts_official(n: usize, side: usize) -> Vec<isize> {
    if n <= side {
        return starts(n, side);
    }
    let step = side / 2;
    let k = (n - side).div_ceil(step) + 1;
    (0..k).map(|i| (i * step).min(n - side) as isize).collect()
}

/// Membrane scores (logits) of a standardised volume `v` (dims `n`, X
/// fastest) already at `PIXEL_A`, in `WINDOW`³ windows padded with zeros
/// where the volume is thinner (as MemBrain-seg; tomograms on the 10 Å
/// grid are often thinner than a window).
pub fn score(dev: &Device, net: &Model, v: &[f32], n: [usize; 3], pass: Pass, progress: &mut dyn FnMut(Progress)) -> Result<(Vec<f32>, Stats)> {
    score_patches_with_cancel(dev, net, v, n, pass, net.window(), None, progress)
}

fn score_patches_with_cancel(
    dev: &Device,
    net: &Model,
    v: &[f32],
    n: [usize; 3],
    pass: Pass,
    patch: usize,
    cancel: Option<&AtomicBool>,
    progress: &mut dyn FnMut(Progress),
) -> Result<(Vec<f32>, Stats)> {
    // Clear the busy marker on success, cancellation and a failed GPU read.
    struct ClearBusy;
    impl Drop for ClearBusy {
        fn drop(&mut self) {
            crate::live::with(|lv| lv.busy = None);
        }
    }
    let _clear_busy = ClearBusy;
    let t0 = Instant::now();
    let win = net.window();
    if !win.is_multiple_of(net.align()) {
        bail!("模型的窗口对齐不符");
    }
    let official = matches!(pass, Pass::Official | Pass::Copies(_));
    let side = [patch; 3];
    let resize = (patch != win).then(|| rescale::FourierResize::new(patch, win));
    let st: [Vec<isize>; 3] = std::array::from_fn(|a| if official { starts_official(n[a], side[a]) } else { starts(n[a], side[a]) });
    let windows = st[0].len() * st[1].len() * st[2].len();
    // Gaussian importance (σ = side/8) so window edges count little, at
    // least 1e-3 (as MONAI's sliding window, which MemBrain-seg uses: the
    // floor is on the 3D weight, not on each axis).
    let g: [Vec<f32>; 3] = std::array::from_fn(|a| {
        let s = side[a] as f32 / 8.0;
        let c = (side[a] as f32 - 1.0) / 2.0;
        (0..side[a]).map(|i| (-((i as f32 - c).powi(2)) / (2.0 * s * s)).exp()).collect()
    });
    let inside = |a: usize, o: isize, i: usize| -> Option<usize> { usize::try_from(o + i as isize).ok().filter(|&k| k < n[a]) };
    // Where tile voxel (x, y, z) sits in the network's input and output,
    // mirrored by `m`: in its axis order (`Model::xyz`), so the tile is
    // gathered and scattered in one pass on the host.
    let xyz = net.xyz();
    let at = |m: [bool; 3], x: usize, y: usize, z: usize| -> usize {
        let f = |a: usize, i: usize| if m[a] { side[a] - 1 - i } else { i };
        let (x, y, z) = (f(0, x), f(1, y), f(2, z));
        if xyz {
            (x * side[1] + y) * side[2] + z
        } else {
            (z * side[1] + y) * side[0] + x
        }
    };
    let win_norm = matches!(net, Model::TmvSegM(_))
        && std::env::var("TMV_SEG_WINNORM").ok().as_deref() == Some("1");
    let tile = |o: [isize; 3], m: [bool; 3]| -> Vec<f32> {
        // Filled in the network's order: its slowest axis in parallel.
        let ax = if xyz { [0, 1, 2] } else { [2, 1, 0] };
        let f = |a: usize, i: usize| if m[a] { side[a] - 1 - i } else { i };
        let mut t = vec![0f32; side[0] * side[1] * side[2]];
        let mut valid = if win_norm { vec![false; side[0] * side[1] * side[2]] } else { Vec::new() };
        t.par_chunks_mut(side[ax[1]] * side[ax[2]]).enumerate().for_each(|(i, slab)| {
            let mut l = [0usize; 3];
            l[ax[0]] = f(ax[0], i);
            for j in 0..side[ax[1]] {
                l[ax[1]] = f(ax[1], j);
                for k in 0..side[ax[2]] {
                    l[ax[2]] = f(ax[2], k);
                    if let (Some(xx), Some(yy), Some(zz)) = (inside(0, o[0], l[0]), inside(1, o[1], l[1]), inside(2, o[2], l[2])) {
                        slab[j * side[ax[2]] + k] = v[(zz * n[1] + yy) * n[0] + xx];
                    }
                }
            }
        });
        if win_norm {
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            for i in 0..side[ax[0]] {
                let mut l = [0usize; 3];
                l[ax[0]] = f(ax[0], i);
                for j in 0..side[ax[1]] {
                    l[ax[1]] = f(ax[1], j);
                    for k in 0..side[ax[2]] {
                        l[ax[2]] = f(ax[2], k);
                        if inside(0, o[0], l[0]).is_some()
                            && inside(1, o[1], l[1]).is_some()
                            && inside(2, o[2], l[2]).is_some()
                        {
                            let idx = (i * side[ax[1]] + j) * side[ax[2]] + k;
                            valid[idx] = true;
                            sum += t[idx] as f64;
                            cnt += 1;
                        }
                    }
                }
            }
            if cnt > 64 {
                let mu = sum / cnt as f64;
                let var = t
                    .iter()
                    .zip(&valid)
                    .filter(|(_, &ok)| ok)
                    .map(|(&x, _)| (x as f64 - mu).powi(2))
                    .sum::<f64>()
                    / cnt as f64;
                let sd = (var.sqrt() as f32).max(1e-4);
                let mu = mu as f32;
                for (x, &ok) in t.iter_mut().zip(&valid) {
                    *x = if ok { (*x - mu) / sd } else { 0.0 };
                }
            }
        }
        t
    };
    let fine_tile = |o: [isize; 3], mirrored: [bool; 3]| -> Vec<f32> {
        // Array axes are fast→slow. MemBrain tensors are [x,y,z], so their
        // fastest array axis is physical Z rather than physical X.
        let axes = if xyz { [2, 1, 0] } else { [0, 1, 2] };
        let bounds = std::array::from_fn(|q| {
            let a = axes[q];
            let start = (-o[a]).clamp(0, patch as isize) as usize;
            let end = (n[a] as isize - o[a]).clamp(0, patch as isize) as usize;
            if mirrored[a] { patch - end..patch - start } else { start..end }
        });
        resize.as_ref().unwrap().shrink_window(bounds, |i, j, k| {
            let mut local = [0; 3];
            for (q, value) in [i, j, k].into_iter().enumerate() {
                let a = axes[q];
                local[a] = if mirrored[a] { patch - 1 - value } else { value };
            }
            let [x, y, z] = std::array::from_fn(|a| (o[a] + local[a] as isize) as usize);
            v[(z * n[1] + y) * n[0] + x]
        })
    };
    // Interpolate only native voxels actually covered by this window, rather
    // than allocating a fine-grid patch³ logit cube (which can exceed100GB).
    let fine_axis: Vec<_> = if patch > win {
        let factor = win as f32 / patch as f32;
        (0..patch).map(|i| {
            let p = ((i as f32 + 0.5) * factor - 0.5).clamp(0.0, (win - 1) as f32);
            let lo = p.floor() as usize;
            (lo, (lo + 1).min(win - 1), p - lo as f32)
        }).collect()
    } else { Vec::new() };
    let len = n[0] * n[1] * n[2];
    let (mut acc, mut wsum) = (vec![0f32; len], vec![0f32; len]);
    // Each copy is blended on its own and the copies averaged (as
    // MemBrain-seg): mirrored windows sit elsewhere, so their weights
    // differ from copy to copy.
    let mut total = vec![0f32; len];
    let mut copies = if let Pass::Copies(k) = pass { k.clamp(1, 8) } else { 8 };
    let mut done = 0;
    let mut c = 0;
    let mut cut_short = None;
    'copies: while c < copies {
        // MemBrain-seg mirrors the whole volume and then places its
        // windows, so along a mirrored axis they sit mirrored too (the same
        // places only when they are spread symmetrically).
        let m = FLIPS[c];
        let sc: [Vec<isize>; 3] = std::array::from_fn(|a| st[a].iter().map(|&s| if m[a] { n[a] as isize - side[a] as isize - s } else { s }).collect());
        for &z0 in &sc[2] {
            for &y0 in &sc[1] {
                for &x0 in &sc[0] {
                    check_cancel_with(cancel)?;
                    if let Pass::Budget(budget_s) = pass {
                        let elapsed = t0.elapsed().as_secs_f64();
                        if c == 0 && done >= 1 && elapsed > (budget_s * 2.5).max(30.0) {
                            bail!("膜分割首轮耗时 {:.1}s 超过预算上限 ({:.0}s)，已中断以便回退几何检测", elapsed, budget_s);
                        }
                    }
                    let clip = |a: usize, o: isize| -> (usize, usize) { (o.max(0) as usize, ((o + side[a] as isize).max(0) as usize).min(n[a])) };
                    let ((bx0, bx1), (by0, by1), (bz0, bz1)) = (clip(0, x0), clip(1, y0), clip(2, z0));
                    crate::live::with(|lv| {
                        if lv.grid == n {
                            lv.busy = Some([bx0, by0, bz0, bx1, by1, bz1]);
                        }
                    });
                    let dims = [1, 1, win, win, win];
                    let r = read_window(|| {
                        let input = if patch > win {
                            fine_tile([x0, y0, z0], m)
                        } else {
                            let input = tile([x0, y0, z0], m);
                            if let Some(resize) = &resize { resize.run(&input) } else { input }
                        };
                        let x = Tensor::<5>::from_data(TensorData::new(input, dims), dev);
                        net.forward(x).try_into_data().map_err(|e| anyhow!("{e}"))
                    });
                    #[cfg(test)]
                    let r = if tests::FAIL_AT.with(|f| f.get()) == Some(done) { Err(anyhow!("the GPU went away")) } else { r };
                    let r = match r {
                        Ok(r) => r,
                        // The copies already finished are a result.
                        Err(e) if c >= 1 => {
                            cut_short = Some(format!("膜分割在第 {}/{copies} 遍中途计算失败（窗口 {}/{}），用的是前 {c} 遍的结果：{e:#}", c + 1, done + 1, windows * copies));
                            break 'copies;
                        }
                        Err(e) => return Err(e).with_context(|| format!("膜分割计算失败（窗口 {}/{}），结果未保存", done + 1, windows * copies)),
                    };
                    let r = if patch < win { resample_linear(&r, [win; 3], side, false) } else { r };
                    let value = |x: usize, y: usize, z: usize| {
                        if patch <= win { return r[at(m, x, y, z)]; }
                        let mut q = [x, y, z];
                        for a in 0..3 { if m[a] { q[a] = patch - 1 - q[a]; } }
                        if xyz { q.swap(0, 2); }
                        let [(x0, x1, tx), (y0, y1, ty), (z0, z1, tz)] = q.map(|i| fine_axis[i]);
                        let at = |x, y, z| r[(z * win + y) * win + x];
                        let l = |x| {
                            let a = at(x, y0, z0) * (1.0 - ty) + at(x, y1, z0) * ty;
                            let b = at(x, y0, z1) * (1.0 - ty) + at(x, y1, z1) * ty;
                            a * (1.0 - tz) + b * tz
                        };
                        l(x0) * (1.0 - tx) + l(x1) * tx
                    };
                    // Each volume plane the window covers, in parallel.
                    let plane = n[0] * n[1];
                    acc.par_chunks_mut(plane).zip(wsum.par_chunks_mut(plane)).enumerate().for_each(|(zz, (pa, pw))| {
                        let z = zz as isize - z0;
                        if z < 0 || z >= side[2] as isize {
                            return;
                        }
                        let z = z as usize;
                        let yr = if patch > win { (by0 as isize - y0) as usize..(by1 as isize - y0) as usize } else { 0..side[1] };
                        let xr = if patch > win { (bx0 as isize - x0) as usize..(bx1 as isize - x0) as usize } else { 0..side[0] };
                        for y in yr {
                            let Some(yy) = inside(1, y0, y) else { continue };
                            let wzy = g[2][z] * g[1][y];
                            for x in xr.clone() {
                                if let Some(xx) = inside(0, x0, x) {
                                    let w = (wzy * g[0][x]).max(1e-3);
                                    pa[yy * n[0] + xx] += w * value(x, y, z);
                                    pw[yy * n[0] + xx] += w;
                                }
                            }
                        }
                    });
                    // What the window found so far, for the viewer (`live`).
                    crate::live::with(|lv| {
                        if lv.grid != n {
                            return;
                        }
                        for z in bz0..bz1 {
                            for y in by0..by1 {
                                let i = (z * n[1] + y) * n[0];
                                for x in bx0..bx1 {
                                    lv.cells[i + x] = u8::from(acc[i + x] > 0.0);
                                }
                            }
                        }
                    });
                    done += 1;
                    progress(Progress { done, total: windows * copies });
                }
            }
        }
        total.par_iter_mut().zip(acc.par_iter_mut().zip(wsum.par_iter_mut())).for_each(|(t, (a, w))| {
            *t += *a / w.max(1e-12);
            (*a, *w) = (0.0, 0.0);
        });
        if let (0, Pass::Budget(budget_s)) = (c, pass) {
            // From the first pass's time, as many copies as fit the budget.
            let per = t0.elapsed().as_secs_f64().max(1e-3);
            copies = match (budget_s / per).floor() as usize + 1 {
                0..=1 => 1,
                2..=3 => 2,
                4..=7 => 4,
                _ => 8,
            };
        }
        c += 1;
    }
    if cut_short.is_some() {
        copies = c;
    }
    total.par_iter_mut().for_each(|t| *t /= copies as f32);
    Ok((total, Stats { copies, cut_short, windows, grid: n, ms: t0.elapsed().as_secs_f64() * 1e3 }))
}

/// A failed readback must remain an error, before blending or label writes.
/// Burn can also panic during a launch, before its fallible readback runs.
fn read_window(forward: impl FnOnce() -> Result<TensorData>) -> Result<Vec<f32>> {
    let data = crate::ctf_gpu::guarded(forward)??;
    let values: Vec<f32> = data.convert::<f32>().try_into_vec().map_err(|e| anyhow!("{e:?}"))?;
    if values.iter().any(|v| !v.is_finite()) {
        bail!("膜分割产生了非有限数值");
    }
    Ok(values)
}

/// Keeps the 26-connected components of `mask` with at least `min` voxels.
/// Returns the kept mask and the number of components kept.
pub fn clean(mask: &[bool], n: [usize; 3], min: usize) -> (Vec<bool>, usize) {
    let len = mask.len();
    let mut parent: Vec<u32> = (0..len as u32).collect();
    fn find(p: &mut [u32], mut i: u32) -> u32 {
        while p[i as usize] != i {
            p[i as usize] = p[p[i as usize] as usize];
            i = p[i as usize];
        }
        i
    }
    let idx = |x: usize, y: usize, z: usize| (z * n[1] + y) * n[0] + x;
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let i = idx(x, y, z);
                if !mask[i] {
                    continue;
                }
                // Earlier neighbours only (13 of 26).
                for dz in -1isize..=0 {
                    for dy in -1isize..=1 {
                        for dx in -1isize..=1 {
                            if (dz, dy, dx) >= (0, 0, 0) {
                                continue;
                            }
                            let (xx, yy, zz) = (x as isize + dx, y as isize + dy, z as isize + dz);
                            if xx < 0 || yy < 0 || zz < 0 || xx >= n[0] as isize || yy >= n[1] as isize {
                                continue;
                            }
                            let j = idx(xx as usize, yy as usize, zz as usize);
                            if mask[j] {
                                let (a, b) = (find(&mut parent, i as u32), find(&mut parent, j as u32));
                                if a != b {
                                    parent[a.max(b) as usize] = a.min(b);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let mut size = vec![0u32; len];
    for i in 0..len {
        if mask[i] {
            let r = find(&mut parent, i as u32);
            size[r as usize] += 1;
        }
    }
    let kept = size.iter().filter(|&&s| s as usize >= min).count();
    let out = (0..len).map(|i| mask[i] && size[find(&mut parent, i as u32) as usize] as usize >= min).collect();
    (out, kept)
}

/// Result on the tomogram's own grid.
pub struct Segmentation {
    /// Logits; membrane where positive.
    pub score: Vec<f32>,
    /// Membrane after removing specks.
    pub mask: Vec<bool>,
    pub components: usize,
    pub stats: Stats,
}

/// Mean and spread of every finite voxel (sums in f64; NaN/Inf-safe).
fn exact_stats(v: &[f32]) -> (f32, f32) {
    let (s, s2, cnt) = v
        .par_iter()
        .fold(
            || (0f64, 0f64, 0usize),
            |(a, b, c), &x| {
                if x.is_finite() {
                    let xf = x as f64;
                    (a + xf, b + xf * xf, c + 1)
                } else {
                    (a, b, c)
                }
            },
        )
        .reduce(|| (0.0, 0.0, 0), |p, q| (p.0 + q.0, p.1 + q.1, p.2 + q.2));
    if cnt == 0 {
        return (0.0, 1.0);
    }
    let k = cnt as f64;
    let mean = s / k;
    let sd = (s2 / k - mean * mean).max(0.0).sqrt();
    (mean as f32, if sd > 1e-12 { sd as f32 } else { 1.0 })
}

/// NumPy rounds to nearest (ties to even), then MemBrain rounds odd sides
/// upward so Fourier padding is symmetric. The validated pixel size >0.5 Å
/// bounds the native side to3200; do not silently clamp fine data to160.
fn physical_patch(pixel_a: f32) -> usize {
    let rounded = (WINDOW as f64 * PIXEL_A as f64 / pixel_a as f64).round_ties_even() as usize;
    (rounded + rounded % 2).max(2)
}

/// Segments the membranes of `values` (dims `n`, X fastest, `pixel_a` Å per
/// voxel), checking an optional request-scoped `cancel` flag at every tile.
pub fn segment(dev: &Device, net: &Model, values: &[f32], n: [usize; 3], pixel_a: f32, pass: Pass, progress: &mut dyn FnMut(Progress)) -> Result<Segmentation> {
    segment_with_cancel(dev, net, values, n, pixel_a, pass, None, progress)
}

pub fn segment_with_cancel(
    dev: &Device,
    net: &Model,
    values: &[f32],
    n: [usize; 3],
    pixel_a: f32,
    pass: Pass,
    cancel: Option<&AtomicBool>,
    progress: &mut dyn FnMut(Progress),
) -> Result<Segmentation> {
    if values.len() != n[0] * n[1] * n[2] {
        bail!("体数据大小和尺寸不符");
    }
    if !(pixel_a.is_finite() && pixel_a > 0.5) {
        bail!("需要像素大小（Å）");
    }
    let m = grid_at(n, pixel_a);
    if m.iter().any(|&k| k < 8) {
        bail!("体积太小：按 10 Å 体素算每边不到 8 个");
    }
    // MemBrain's rescale-patches operates on the native grid: normalize the
    // original tomogram once, FFT-resize each physical patch to 160³, and
    // resize its logits back before Gaussian blending. Whole-volume spatial
    // interpolation changes both the input spectrum and window positions.
    if matches!(net, Model::MemBrain(_)) && matches!(pass, Pass::Official | Pass::Copies(_)) && pixel_a != PIXEL_A {
        let patch = physical_patch(pixel_a);
        let (mean, std) = exact_stats(values);
        let norm: Vec<f32> = values.par_iter().map(|&x| if x.is_finite() { (x-mean)/std } else { 0.0 }).collect();
        // The desktop initially allocates its historical 10 Å preview grid.
        // Keep live windows and final labels on this inference grid instead.
        crate::live::with(|map| {
            if map.full == n && map.grid != n {
                map.grid = n;
                map.cells = vec![0; values.len()];
                map.busy = None;
            }
        });
        let (score, stats) = score_patches_with_cancel(dev, net, &norm, n, pass, patch, cancel, progress)?;
        let min = (MIN_NM3 / (pixel_a/10.0).powi(3)).round().max(1.0) as usize;
        let (mask, components) = clean(&score.iter().map(|&s| s>0.0).collect::<Vec<_>>(), n, min);
        return Ok(Segmentation { score, mask, components, stats });
    }
    // TmvSegNet-M v2 is trained across 7-16 Å/px multi-scale zoom + WBP degradation and
    // cleared the native-grid parity gate (Nav34: 2.03x speedup, +0.0024 SD@2nm, zero YZ
    // cleft bridges; TS_041_B raw WBP: +0.131 SD@2nm). Default ON for 9-16.5 Å/px unless
    // explicitly disabled via TMV_SEG_NATIVE=0.
    let is_tmv_seg = matches!(net, Model::TmvSegM(_));
    let use_native_tmv = is_tmv_seg
        && pixel_a >= 9.0
        && pixel_a <= 16.5
        && std::env::var("TMV_SEG_NATIVE").ok().as_deref() != Some("0");
    let use_hyst = is_tmv_seg
        && std::env::var("TMV_SEG_HYST").ok().as_deref() != Some("0");
    let use_pyramid = is_tmv_seg
        && pixel_a < 11.5
        && std::env::var("TMV_SEG_PYRAMID").ok().as_deref() != Some("0");
    if use_native_tmv {
        let (mean, std) = exact_stats(values);
        let norm: Vec<f32> = values.par_iter().map(|&x| if x.is_finite() { (x - mean) / std } else { 0.0 }).collect();
        crate::live::with(|map| {
            if map.full == n && map.grid != n {
                map.grid = n;
                map.cells = vec![0; values.len()];
                map.busy = None;
            }
        });
        check_cancel_with(cancel)?;
        let (mut score, mut stats) = score_patches_with_cancel(dev, net, &norm, n, pass, net.window(), cancel, progress)?;
        let coarse_promoted = if use_pyramid {
            let (l_c, c_stats) = run_coarse_pyramid_level(dev, net, &norm, n, pixel_a, cancel, progress)?;
            stats.windows += c_stats.windows;
            stats.ms += c_stats.ms;
            let (fused, prom) = fuse_coarse_pyramid_ridge(&score, &l_c, n, pixel_a);
            score = fused;
            Some(prom)
        } else {
            None
        };
        let mut raw_mask = if use_hyst {
            recover_sheet_geodesic(&score, n, pixel_a, 0.0, -0.75, 6.0, 1.5)
        } else {
            score.iter().map(|&s| s > 0.0).collect()
        };
        if let Some(prom) = coarse_promoted {
            for (dst, p) in raw_mask.iter_mut().zip(prom.into_iter()) {
                *dst |= p;
            }
        }
        let min = (MIN_NM3 / (pixel_a / 10.0).powi(3)).round().max(1.0) as usize;
        let (mask, components) = clean(&raw_mask, n, min);
        return Ok(Segmentation { score, mask, components, stats });
    }
    let (mean, std) = exact_stats(values);
    let norm: Vec<f32> = values.par_iter().map(|&x| if x.is_finite() { (x - mean) / std } else { 0.0 }).collect();
    let small = resample(&norm, n, m);
    // Standardise again at the network's scale (the low-pass narrows it),
    // over every voxel: a sample (every 16th of 512² × 128) shifted the
    // scores enough to cost 0.01 Dice against MemBrain-seg.
    let (m2, s2) = exact_stats(&small);
    let small: Vec<f32> = small.into_par_iter().map(|x| (x - m2) / s2).collect();
    check_cancel_with(cancel)?;
    let (logits, mut stats) = score_patches_with_cancel(dev, net, &small, m, pass, net.window(), cancel, progress)?;
    // M1 fix for TmvSegNet-M: interpolate logits ONCE to native coordinates, optionally fuse
    // fine-guarded ridge-only coarse pyramid proposals, and run ONE unified physical-space recovery
    // + native cleanup (no double-decision -0.25 return chop!).
    if is_tmv_seg {
        let l_fine = resample_linear(&logits, m, n, false);
        drop(logits);
        let (score, coarse_promoted) = if use_pyramid {
            let (l_c, c_stats) = run_coarse_pyramid_level(dev, net, &norm, n, pixel_a, cancel, progress)?;
            stats.windows += c_stats.windows;
            stats.ms += c_stats.ms;
            let (fused, prom) = fuse_coarse_pyramid_ridge(&l_fine, &l_c, n, pixel_a);
            (fused, Some(prom))
        } else {
            (l_fine, None)
        };
        drop(norm);
        let mut raw_mask = if use_hyst {
            recover_sheet_geodesic(&score, n, pixel_a, 0.0, -0.75, 6.0, 1.5)
        } else {
            score.iter().map(|&s| s > 0.0).collect()
        };
        if let Some(prom) = coarse_promoted {
            for (dst, p) in raw_mask.iter_mut().zip(prom.into_iter()) {
                *dst |= p;
            }
        }
        let min = (MIN_NM3 / (pixel_a / 10.0).powi(3)).round().max(1.0) as usize;
        let (mask, components) = clean(&raw_mask, n, min);
        return Ok(Segmentation { score, mask, components, stats });
    }
    drop(norm);
    let min = (MIN_NM3 / (PIXEL_A / 10.0).powi(3)).round() as usize;
    let raw_mask: Vec<bool> = logits.iter().map(|&s| s > 0.0).collect();
    let (kept, components) = clean(&raw_mask, m, min);
    // Return logits without destructive Gaussian pre-blur so thin tilted walls survive on coarse grids.
    let score = resample_linear(&logits, m, n, false);
    // Keep a voxel when its returned score survives and the nearest network voxel
    // belongs to a kept component.
    let near: [Vec<usize>; 3] = std::array::from_fn(|a| (0..n[a]).map(|i| (((i as f32 + 0.5) * m[a] as f32 / n[a] as f32) as usize).min(m[a] - 1)).collect());
    let mut mask = vec![false; score.len()];
    mask.par_chunks_mut(n[0] * n[1]).enumerate().for_each(|(z, plane)| {
        for (y, row) in plane.chunks_mut(n[0]).enumerate() {
            for (x, o) in row.iter_mut().enumerate() {
                let i = (z * n[1] + y) * n[0] + x;
                *o = score[i] > 0.0 && kept[(near[2][z] * m[1] + near[1][y]) * m[0] + near[0][x]];
            }
        }
    });
    Ok(Segmentation { score, mask, components, stats })
}

/// Runs the coarse (~15 Å/px) pyramid level of TmvSegNet-M v2 for fine-spacing inputs (`<11.5 Å/px`)
/// using complete-block 2x binning when `pixel_a ∈ [6.5, 8.2]` Å (e.g. 7.63 -> 15.25 Å/px) or
/// anti-aliased downsampling to 15.0 Å/px, returning coarse logits upsampled linearly to `n`.
fn run_coarse_pyramid_level(
    dev: &Device,
    net: &Model,
    norm_native: &[f32],
    n: [usize; 3],
    pixel_a: f32,
    cancel: Option<&AtomicBool>,
    progress: &mut dyn FnMut(Progress),
) -> Result<(Vec<f32>, Stats)> {
    const COARSE_TARGET_A: f32 = 15.0;
    let use_exact_bin2 = pixel_a >= 6.5 && pixel_a <= 8.2 && n[0] >= 16 && n[1] >= 16 && n[2] >= 16;
    let mc: [usize; 3] = if use_exact_bin2 {
        [n[0] / 2, n[1] / 2, n[2] / 2]
    } else {
        std::array::from_fn(|a| ((n[a] as f32 * pixel_a / COARSE_TARGET_A).round() as usize).clamp(8, n[a]))
    };
    let coarse_raw: Vec<f32> = if use_exact_bin2 {
        let [nx, ny, _nz] = n;
        let [cx, cy, cz] = mc;
        let mut out = vec![0.0f32; cx * cy * cz];
        out.par_chunks_mut(cx * cy).enumerate().for_each(|(z, plane)| {
            let z0 = z * 2;
            let z1 = z0 + 1;
            for y in 0..cy {
                let y0 = y * 2;
                let y1 = y0 + 1;
                for x in 0..cx {
                    let x0 = x * 2;
                    let x1 = x0 + 1;
                    let mut sum = 0.0f32;
                    for zz in [z0, z1] {
                        let zo = zz * ny * nx;
                        for yy in [y0, y1] {
                            let yo = zo + yy * nx;
                            sum += norm_native[yo + x0] + norm_native[yo + x1];
                        }
                    }
                    plane[y * cx + x] = sum * 0.125;
                }
            }
        });
        out
    } else {
        resample(norm_native, n, mc)
    };
    let (m_c, s_c) = exact_stats(&coarse_raw);
    let coarse_norm: Vec<f32> = coarse_raw.into_par_iter().map(|x| (x - m_c) / s_c).collect();
    check_cancel_with(cancel)?;
    // Cap coarse pyramid at 2 TTA copies (~1/8 voxels -> ~3-5s on Apple Silicon!)
    let (logits_c, stats_c) = score_patches_with_cancel(dev, net, &coarse_norm, mc, Pass::Copies(2), net.window(), cancel, progress)?;
    let up_c = resample_linear(&logits_c, mc, n, false);
    Ok((up_c, stats_c))
}

#[inline]
fn sample_trilinear_opt(v: &[f32], n: [usize; 3], x: f32, y: f32, z: f32) -> Option<f32> {
    let [nx, ny, nz] = n;
    if x < 0.0 || y < 0.0 || z < 0.0 || x > (nx - 1) as f32 || y > (ny - 1) as f32 || z > (nz - 1) as f32 {
        return None;
    }
    let x0 = (x.floor() as usize).min(nx - 1);
    let y0 = (y.floor() as usize).min(ny - 1);
    let z0 = (z.floor() as usize).min(nz - 1);
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let fz = z - z0 as f32;
    let at = |ix: usize, iy: usize, iz: usize| v[(iz * ny + iy) * nx + ix];
    let c00 = at(x0, y0, z0) * (1.0 - fx) + at(x1, y0, z0) * fx;
    let c10 = at(x0, y1, z0) * (1.0 - fx) + at(x1, y1, z0) * fx;
    let c01 = at(x0, y0, z1) * (1.0 - fx) + at(x1, y0, z1) * fx;
    let c11 = at(x0, y1, z1) * (1.0 - fx) + at(x1, y1, z1) * fx;
    let c0 = c00 * (1.0 - fy) + c10 * fy;
    let c1 = c01 * (1.0 - fy) + c11 * fy;
    Some(c0 * (1.0 - fz) + c1 * fz)
}

/// Computes local unit sheet normal at `(x, y, z)` from the most-negative Hessian curvature of `field`.
#[inline]
fn sheet_normal_from_hessian(field: &[f32], n: [usize; 3], x: usize, y: usize, z: usize, apix_nm: f32) -> Option<[f32; 3]> {
    let [nx, ny, nz] = n;
    if x == 0 || y == 0 || z == 0 || x + 1 >= nx || y + 1 >= ny || z + 1 >= nz {
        return None;
    }
    let h = crate::autoseg::scale_space::hessian_at(field, n, [apix_nm; 3], apix_nm.max(1.0), x, y, z);
    let (evals, _v_small, v_major) = crate::autoseg::scale_space::eigen3_sorted(h);
    // Require genuine negative ridge curvature (not a valley or flat floor)
    if evals[2] >= -1e-4 {
        return None;
    }
    let len = (v_major[0] * v_major[0] + v_major[1] * v_major[1] + v_major[2] * v_major[2]).sqrt();
    if len < 1e-6 {
        return None;
    }
    Some([v_major[0] / len, v_major[1] / len, v_major[2] / len])
}

/// Checks the protected cleft sandwich veto (Astra + Fable R2): returns `true` if voxel `(x, y, z)`
/// has `l_fine <= 0` AND along ANY opposing direction pair (coarse normal `nc`, its two tangent axes,
/// or the 3 principal axes) within `(2.0, 9.0] nm` BOTH `+d` and `-d` hit positive fine-level walls
/// (`l_fine > 0`). Defeats 1-voxel perpendicular cleft bridges whose coarse normal aligns parallel to
/// the walls (Astra R2 attack vector) while leaving genuinely missed sheets untouched!
#[inline]
fn is_cleft_sandwiched(l_fine: &[f32], n: [usize; 3], x: f32, y: f32, z: f32, n_dir: [f32; 3], apix_nm: f32) -> bool {
    let Some(v0) = sample_trilinear_opt(l_fine, n, x, y, z) else { return false };
    if v0 > 0.0 {
        return false;
    }
    let inv_a = 1.0 / apix_nm.max(0.05);
    // Build orthonormal basis around `n_dir` + Cartesian axes (covers oblique & orthogonal clefts alike!)
    let ref_v = if n_dir[2].abs() < 0.8 { [0.0f32, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let u0 = [
        ref_v[1] * n_dir[2] - ref_v[2] * n_dir[1],
        ref_v[2] * n_dir[0] - ref_v[0] * n_dir[2],
        ref_v[0] * n_dir[1] - ref_v[1] * n_dir[0],
    ];
    let ul = (u0[0] * u0[0] + u0[1] * u0[1] + u0[2] * u0[2]).sqrt().max(1e-6);
    let u = [u0[0] / ul, u0[1] / ul, u0[2] / ul];
    let v = [
        n_dir[1] * u[2] - n_dir[2] * u[1],
        n_dir[2] * u[0] - n_dir[0] * u[2],
        n_dir[0] * u[1] - n_dir[1] * u[0],
    ];
    let dirs = [n_dir, u, v, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for dir in dirs {
        let mut pos_hit = false;
        let mut neg_hit = false;
        for &s_nm in &[2.2f32, 3.6, 5.0, 6.4, 7.8, 9.0] {
            let d = s_nm * inv_a;
            if !pos_hit {
                if let Some(vp) = sample_trilinear_opt(l_fine, n, x + d * dir[0], y + d * dir[1], z + d * dir[2]) {
                    if vp > 0.0 {
                        pos_hit = true;
                    }
                }
            }
            if !neg_hit {
                if let Some(vn) = sample_trilinear_opt(l_fine, n, x - d * dir[0], y - d * dir[1], z - d * dir[2]) {
                    if vn > 0.0 {
                        neg_hit = true;
                    }
                }
            }
            if pos_hit && neg_hit {
                return true;
            }
        }
    }
    false
}

/// Fine-guarded, ridge-only coarse-to-fine membrane pyramid fusion (tri-party Round-2 reconciled).
///
/// Coarse logits `l_coarse` NEVER blindly merge into `l_fine`:
/// 1. Only strict coarse ridge crests (`l_coarse(c) > tau_c` AND local maximum along `±n_c` at 1.5 & 3.0 nm)
///    can propose additions.
/// 2. Any voxel sandwiched between two positive fine walls within 2–9 nm along `±n_c` is HARD-VETOED.
/// 3. Promoted voxels occupy ONLY a thin `±2.0 nm` terminal bilayer band around non-vetoed crests
///    (and NEVER re-seed geodesic recovery, keeping 12–15 nm clefts cleanly separated).
fn fuse_coarse_pyramid_ridge(
    l_fine: &[f32],
    l_coarse: &[f32],
    n: [usize; 3],
    pixel_a: f32,
) -> (Vec<f32>, Vec<bool>) {
    let [nx, ny, nz] = n;
    let total = nx * ny * nz;
    let apix_nm = (pixel_a * 0.1).max(0.05);
    let inv_a = 1.0 / apix_nm;
    let mut fused = l_fine.to_vec();
    let mut promoted = vec![false; total];
    if !l_coarse.par_iter().any(|&v| v > 0.15) {
        return (fused, promoted);
    }

    // Smooth coarse logits lightly (sigma = 1.8 nm) for noise-free sheet normals
    let sig = [(1.8 * inv_a).clamp(0.8, 4.0) as f64; 3];
    let c_clamped: Vec<f32> = l_coarse.par_iter().map(|&v| v.clamp(-4.0, 4.0)).collect();
    let c_smooth = crate::autoseg::scale_space::gauss3_aniso(&c_clamped, n, sig);
    drop(c_clamped);

    // Phase 1 (parallel): find non-vetoed coarse ridge crests `(idx, normal, tau_c)`
    let crests: Vec<(usize, [f32; 3], f32)> = (1..nz.saturating_sub(1))
        .into_par_iter()
        .flat_map_iter(|z| {
            let mut local = Vec::new();
            for y in 1..ny.saturating_sub(1) {
                let row = (z * ny + y) * nx;
                for x in 1..nx.saturating_sub(1) {
                    let i = row + x;
                    let lc = l_coarse[i];
                    if lc <= 0.15 {
                        continue;
                    }
                    let lf = l_fine[i];
                    let tau_c = 0.35 * (-lf / 1.5).clamp(0.0, 1.0) + 0.10;
                    if lc <= tau_c {
                        continue;
                    }
                    let Some(nc) = sheet_normal_from_hessian(&c_smooth, n, x, y, z, apix_nm) else {
                        continue;
                    };
                    let xf = x as f32;
                    let yf = y as f32;
                    let zf = z as f32;
                    // Strict ridge crest test along coarse normal at 1.5 nm and 3.0 nm
                    let mut is_ridge = true;
                    for &s_nm in &[1.5f32, 3.0] {
                        let d = s_nm * inv_a;
                        let vp = sample_trilinear_opt(&c_smooth, n, xf + d * nc[0], yf + d * nc[1], zf + d * nc[2])
                            .unwrap_or(f32::NEG_INFINITY);
                        let vn = sample_trilinear_opt(&c_smooth, n, xf - d * nc[0], yf - d * nc[1], zf - d * nc[2])
                            .unwrap_or(f32::NEG_INFINITY);
                        if c_smooth[i] + 1e-4 < vp || c_smooth[i] + 1e-4 < vn {
                            is_ridge = false;
                            break;
                        }
                    }
                    if !is_ridge {
                        continue;
                    }
                    if is_cleft_sandwiched(l_fine, n, xf, yf, zf, nc, apix_nm) {
                        continue;
                    }
                    local.push((i, nc, tau_c));
                }
            }
            local
        })
        .collect();

    // Phase 2: paint thin terminal +/- 2.0 nm bilayer band around each verified coarse ridge crest
    let half_w_nm = 2.0f32;
    let r_vox = (half_w_nm * inv_a).ceil().clamp(1.0, 4.0) as isize;
    for (ci, nc, tau_c) in crests {
        let cz = ci / (nx * ny);
        let rem = ci % (nx * ny);
        let cy = rem / nx;
        let cx = rem % nx;
        for dz in -r_vox..=r_vox {
            let zz = cz as isize + dz;
            if zz < 0 || zz >= nz as isize { continue; }
            for dy in -r_vox..=r_vox {
                let yy = cy as isize + dy;
                if yy < 0 || yy >= ny as isize { continue; }
                for dx in -r_vox..=r_vox {
                    let xx = cx as isize + dx;
                    if xx < 0 || xx >= nx as isize { continue; }
                    let d_nm = [dx as f32 * apix_nm, dy as f32 * apix_nm, dz as f32 * apix_nm];
                    let dn = (d_nm[0] * nc[0] + d_nm[1] * nc[1] + d_nm[2] * nc[2]).abs();
                    let d2 = d_nm[0] * d_nm[0] + d_nm[1] * d_nm[1] + d_nm[2] * d_nm[2];
                    let dt2 = (d2 - dn * dn).max(0.0);
                    if dn > half_w_nm || dt2 > (1.5 * apix_nm).powi(2) {
                        continue;
                    }
                    let j = (zz as usize * ny + yy as usize) * nx + xx as usize;
                    if l_coarse[j] <= 0.0 || promoted[j] {
                        continue;
                    }
                    if is_cleft_sandwiched(l_fine, n, xx as f32, yy as f32, zz as f32, nc, apix_nm) {
                        continue;
                    }
                    promoted[j] = true;
                    fused[j] = fused[j].max(l_coarse[j] - tau_c);
                }
            }
        }
    }
    (fused, promoted)
}

/// Physical-space sheet-constrained geodesic recovery (tri-party Round-2 reconciled).
///
/// Grows from confident anchors (`logits > hi`) along the local membrane tangent plane ONLY:
/// - `max_tan_nm = 6.0 nm`, frozen-plane cumulative normal departure `max_norm_nm = 1.5 nm`
///   (Fable's theorem: worst-case single-wall drift <= 2.39 nm, two-sided <= 4.78 nm < 7 nm inner
///    clearance of a 12 nm cleft!).
/// - Physical ±2.5 nm normal-ridge crest guard + distinct-anchor-component coplanarity check (<= 2.5 nm).
fn recover_sheet_geodesic(
    logits: &[f32],
    n: [usize; 3],
    pixel_a: f32,
    hi: f32,
    lo: f32,
    max_tan_nm: f32,
    max_norm_nm: f32,
) -> Vec<bool> {
    let [nx, ny, nz] = n;
    let total = nx * ny * nz;
    let apix_nm = (pixel_a * 0.1).max(0.05);
    let inv_a = 1.0 / apix_nm;

    let mut mask = vec![false; total];
    let mut comp_id = vec![0u32; total];
    let mut n_anchors = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > hi {
            mask[i] = true;
            n_anchors += 1;
        }
    }
    if n_anchors == 0 {
        return mask;
    }

    // Label 26-connected anchor components so distinct opposing walls cannot bridge across a cleft!
    let mut next_comp = 1u32;
    let mut stack = Vec::new();
    for start in 0..total {
        if !mask[start] || comp_id[start] != 0 {
            continue;
        }
        let cid = next_comp;
        next_comp = next_comp.saturating_add(1);
        comp_id[start] = cid;
        stack.push(start);
        while let Some(i) = stack.pop() {
            let z = i / (nx * ny);
            let rem = i % (nx * ny);
            let y = rem / nx;
            let x = rem % nx;
            for dz in -1isize..=1 {
                let zz = z as isize + dz;
                if zz < 0 || zz >= nz as isize { continue; }
                for dy in -1isize..=1 {
                    let yy = y as isize + dy;
                    if yy < 0 || yy >= ny as isize { continue; }
                    for dx in -1isize..=1 {
                        if dx == 0 && dy == 0 && dz == 0 { continue; }
                        let xx = x as isize + dx;
                        if xx < 0 || xx >= nx as isize { continue; }
                        let j = (zz as usize * ny + yy as usize) * nx + xx as usize;
                        if mask[j] && comp_id[j] == 0 {
                            comp_id[j] = cid;
                            stack.push(j);
                        }
                    }
                }
            }
        }
    }

    // Smooth probability field at sigma = 2.2 nm for stable sheet normals
    let prob: Vec<f32> = logits.par_iter().map(|&v| 1.0 / (1.0 + (-v.clamp(-8.0, 8.0)).exp())).collect();
    let sig = [(2.2 * inv_a).clamp(0.8, 4.0) as f64; 3];
    let p_smooth = crate::autoseg::scale_space::gauss3_aniso(&prob, n, sig);
    drop(prob);

    #[derive(Clone, Copy)]
    struct FrontNode {
        idx: usize,
        comp: u32,
        tan_dist_nm: f32,
        seed_pos_nm: [f32; 3],
        seed_norm: [f32; 3],
        cur_norm: [f32; 3],
    }

    let mut queue: std::collections::VecDeque<FrontNode> = std::collections::VecDeque::new();
    let mut seed_plane: Vec<([f32; 3], [f32; 3])> = Vec::new();
    let mut plane_idx = vec![u32::MAX; total];

    // Enqueue only boundary anchor voxels that touch at least one candidate weak voxel (`logits > lo`)
    for z in 1..nz.saturating_sub(1) {
        for y in 1..ny.saturating_sub(1) {
            let row = (z * ny + y) * nx;
            for x in 1..nx.saturating_sub(1) {
                let i = row + x;
                if !mask[i] {
                    continue;
                }
                let mut touches_weak = false;
                'nbr: for dz in -1isize..=1 {
                    for dy in -1isize..=1 {
                        for dx in -1isize..=1 {
                            if dx == 0 && dy == 0 && dz == 0 { continue; }
                            let j = ((z as isize + dz) as usize * ny + (y as isize + dy) as usize) * nx + (x as isize + dx) as usize;
                            if !mask[j] && logits[j] > lo {
                                touches_weak = true;
                                break 'nbr;
                            }
                        }
                    }
                }
                if !touches_weak {
                    continue;
                }
                let Some(nrm) = sheet_normal_from_hessian(&p_smooth, n, x, y, z, apix_nm) else {
                    continue;
                };
                let pos_nm = [x as f32 * apix_nm, y as f32 * apix_nm, z as f32 * apix_nm];
                let pid = seed_plane.len() as u32;
                seed_plane.push((pos_nm, nrm));
                plane_idx[i] = pid;
                queue.push_back(FrontNode {
                    idx: i,
                    comp: comp_id[i],
                    tan_dist_nm: 0.0,
                    seed_pos_nm: pos_nm,
                    seed_norm: nrm,
                    cur_norm: nrm,
                });
            }
        }
    }

    // Physical-space tangential BFS with strict cleft-prevention invariants
    let ridge_s_vox = 2.5 * inv_a;
    while let Some(cur) = queue.pop_front() {
        let z = cur.idx / (nx * ny);
        let rem = cur.idx % (nx * ny);
        let y = rem / nx;
        let x = rem % nx;
        for dz in -1isize..=1 {
            let zz = z as isize + dz;
            if zz < 1 || zz + 1 >= nz as isize { continue; }
            for dy in -1isize..=1 {
                let yy = y as isize + dy;
                if yy < 1 || yy + 1 >= ny as isize { continue; }
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 && dz == 0 { continue; }
                    let xx = x as isize + dx;
                    if xx < 1 || xx + 1 >= nx as isize { continue; }
                    let j = (zz as usize * ny + yy as usize) * nx + xx as usize;
                    if mask[j] || logits[j] <= lo {
                        continue;
                    }
                    let step_nm = [dx as f32 * apix_nm, dy as f32 * apix_nm, dz as f32 * apix_nm];
                    let step_len = (step_nm[0] * step_nm[0] + step_nm[1] * step_nm[1] + step_nm[2] * step_nm[2]).sqrt();
                    let next_tan = cur.tan_dist_nm + step_len;
                    if next_tan > max_tan_nm {
                        continue;
                    }
                    // Guard 2: tangential step within 27° of local sheet tangent plane
                    let d_dot_n = (step_nm[0] * cur.cur_norm[0] + step_nm[1] * cur.cur_norm[1] + step_nm[2] * cur.cur_norm[2]).abs();
                    if d_dot_n > 0.45 * step_len {
                        continue;
                    }
                    // Guard 3: cumulative displacement from frozen seed tangent plane <= 1.5 nm
                    let pos_j = [xx as f32 * apix_nm, yy as f32 * apix_nm, zz as f32 * apix_nm];
                    let rel = [
                        pos_j[0] - cur.seed_pos_nm[0],
                        pos_j[1] - cur.seed_pos_nm[1],
                        pos_j[2] - cur.seed_pos_nm[2],
                    ];
                    let cum_dn = (rel[0] * cur.seed_norm[0] + rel[1] * cur.seed_norm[1] + rel[2] * cur.seed_norm[2]).abs();
                    if cum_dn > max_norm_nm {
                        continue;
                    }
                    // Guard 4: physical ±2.5 nm normal-ridge check (forbids entering a cleft valley!)
                    let mut n_j = sheet_normal_from_hessian(&p_smooth, n, xx as usize, yy as usize, zz as usize, apix_nm)
                        .unwrap_or(cur.cur_norm);
                    let align = n_j[0] * cur.cur_norm[0] + n_j[1] * cur.cur_norm[1] + n_j[2] * cur.cur_norm[2];
                    if align < 0.0 {
                        n_j = [-n_j[0], -n_j[1], -n_j[2]];
                    }
                    // Normal turning rate limit (<= 1/20 nm^-1 -> cos >= cos(step/20))
                    if align.abs() < (step_len / 20.0).cos().min(0.85) {
                        n_j = cur.cur_norm;
                    }
                    let vp = sample_trilinear_opt(logits, n, xx as f32 + ridge_s_vox * n_j[0], yy as f32 + ridge_s_vox * n_j[1], zz as f32 + ridge_s_vox * n_j[2])
                        .unwrap_or(logits[j] - 1.0);
                    let vn = sample_trilinear_opt(logits, n, xx as f32 - ridge_s_vox * n_j[0], yy as f32 - ridge_s_vox * n_j[1], zz as f32 - ridge_s_vox * n_j[2])
                        .unwrap_or(logits[j] - 1.0);
                    if logits[j] < 0.5 * (vp + vn) {
                        continue;
                    }
                    // Guard 5: never bridge two non-coplanar anchor components across a cleft!
                    let mut bad_bridge = false;
                    'chk: for cz in -1isize..=1 {
                        for cy in -1isize..=1 {
                            for cx in -1isize..=1 {
                                let k = ((zz + cz) as usize * ny + (yy + cy) as usize) * nx + (xx + cx) as usize;
                                let other_c = comp_id[k];
                                if other_c != 0 && other_c != cur.comp {
                                    let pid = plane_idx[k];
                                    if pid != u32::MAX {
                                        let (p_b, n_b) = seed_plane[pid as usize];
                                        let off = ((pos_j[0] - p_b[0]) * n_b[0]
                                            + (pos_j[1] - p_b[1]) * n_b[1]
                                            + (pos_j[2] - p_b[2]) * n_b[2])
                                            .abs();
                                        if off > 2.5 {
                                            bad_bridge = true;
                                            break 'chk;
                                        }
                                    } else {
                                        bad_bridge = true;
                                        break 'chk;
                                    }
                                }
                            }
                        }
                    }
                    if bad_bridge {
                        continue;
                    }
                    mask[j] = true;
                    comp_id[j] = cur.comp;
                    plane_idx[j] = plane_idx[cur.idx];
                    queue.push_back(FrontNode {
                        idx: j,
                        comp: cur.comp,
                        tan_dist_nm: next_tan,
                        seed_pos_nm: cur.seed_pos_nm,
                        seed_norm: cur.seed_norm,
                        cur_norm: n_j,
                    });
                }
            }
        }
    }
    mask
}

/// Material the vesicles found among the membranes go to.
pub const VESICLE_MATERIAL: &str = "囊泡";
pub const VESICLE_COLOR: [u8; 3] = [92, 190, 60];

/// Material microtubules (`crate::filaments`) go to.
pub const TUBE_MATERIAL: &str = "微管";
pub const TUBE_COLOR: [u8; 3] = [240, 110, 20];

/// Writes `mask` (dims `n`, `pixel_a` Å per voxel) into `l` in one undo step:
/// vesicles (`vesicles::find`) as "囊泡", the other membranes as "膜", and
/// the microtubule voxels `tubes` (when given) as "微管". Returns the changed
/// slices, the membrane label and the vesicles.
pub fn apply(l: &mut crate::labels::Labels, mask: &[bool], tubes: Option<&[bool]>, n: [usize; 3], pixel_a: f32, guard: u16) -> (Vec<usize>, u16, Vec<vesicles::Vesicle>) {
    let (ves, is_ves) = vesicles::find(mask, n, pixel_a);
    let label = l.material_label(MATERIAL, COLOR);
    let vlabel = if ves.is_empty() { 0 } else { l.material_label(VESICLE_MATERIAL, VESICLE_COLOR) };
    let tubes = tubes.filter(|t| t.iter().any(|&b| b));
    let tlabel = if tubes.is_some() { l.material_label(TUBE_MATERIAL, TUBE_COLOR) } else { 0 };
    let plane = n[0] * n[1];
    let tube = |i: usize| tubes.is_some_and(|t| t[i]);
    let classes: Vec<(usize, Vec<u16>)> = (0..n[2])
        .filter(|&z| (z * plane..(z + 1) * plane).any(|i| mask[i] || tube(i)))
        .map(|z| {
            let class = |i: usize| if is_ves[i] { vlabel } else if mask[i] { label } else if tube(i) { tlabel } else { 0 };
            (z, (z * plane..(z + 1) * plane).map(class).collect())
        })
        .collect();
    (l.apply_classes(&classes, guard), label, ves)
}

/// Writes `mask` and `tubes` (dims `n`) into the label map beside `image`
/// (see `apply`), keeping labels already there; returns the label file.
/// Always writes a stack, including when there are no labels.
pub fn write_labels(image: &str, n: [usize; 3], mask: &[bool], tubes: Option<&[bool]>, pixel_a: f32) -> Result<String> {
    Ok(write_labels_found(image, n, mask, tubes, pixel_a)?.0)
}

/// `write_labels`, also returning the vesicles found.
fn write_labels_found(image: &str, n: [usize; 3], mask: &[bool], tubes: Option<&[bool]>, pixel_a: f32) -> Result<(String, Vec<vesicles::Vesicle>)> {
    write_labels_found_at(image, None, n, mask, tubes, pixel_a, true)
}

/// Writes membrane/vesicle/microtubule labels to an explicit `out_labels` path (or
/// an isolated `<image>.membranes.labels.tif` path when `allow_overwrite_manual` is false
/// and a manual `.labels.tif` already exists beside `image`), never silently clobbering
/// manual annotations.
fn write_labels_found_at(
    image: &str,
    out_labels: Option<&Path>,
    n: [usize; 3],
    mask: &[bool],
    tubes: Option<&[bool]>,
    pixel_a: f32,
    allow_overwrite_manual: bool,
) -> Result<(String, Vec<vesicles::Vesicle>)> {
    let default_path = PathBuf::from(crate::labels::labels_path(image, 0));
    let target = match out_labels {
        Some(p) => {
            crate::artifacts::guard_output(None, p, Some(Path::new(image)), allow_overwrite_manual)?
        }
        None => {
            if !allow_overwrite_manual && default_path.exists() {
                PathBuf::from(format!("{image}.membranes.labels.tif"))
            } else {
                default_path
            }
        }
    };
    let mut l = if allow_overwrite_manual && target.exists() {
        crate::labels::Labels::load(&target, n[0], n[1], n[2])?
    } else {
        crate::labels::Labels::new(n[0], n[1], n[2])
    };
    let (_, _, ves) = apply(&mut l, mask, tubes, n, pixel_a, 0);
    if let Some(parent) = target.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    l.write_stack(&target)?;
    Ok((target.to_string_lossy().into_owned(), ves))
}

/// What `segment_file` found and wrote.
#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct FileResult {
    /// The tomogram segmented.
    pub image: String,
    /// Its label map (materials 膜, 囊泡, 微管), which the app opens with it.
    pub labels: String,
    /// `<image>.membranes.json`: this result.
    pub summary: String,
    /// `<image>.vesicles.csv`: one vesicle per row.
    pub vesicles_csv: String,
    pub pixel_a: f64,
    pub shape: [usize; 3],
    pub components: usize,
    pub voxels: usize,
    pub vesicles: Vec<vesicles::Vesicle>,
    /// Lengths of the microtubules found, nm.
    pub microtubules: Vec<f32>,
    pub seconds: f64,
    /// Mirrored copies the segmentation averaged (8 when all went well).
    pub copies: usize,
    /// Set when the GPU failed part of the way and the result is from the
    /// copies finished before (`Stats::cut_short`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Segments the membranes of the tomogram file `image` with the model
/// file `model`, finds vesicles and microtubules, and writes the label map
/// beside it with a summary (`<image>.membranes.json`) and a vesicle table
/// (`<image>.vesicles.csv`). `progress` gets (stage, done, total).
pub fn segment_file(dev: &Device, model: &Path, image: &str, progress: &(dyn Fn(&str, usize, usize) + Sync)) -> Result<FileResult> {
    segment_file_to(dev, model, image, None, Pass::Official, false, progress)
}

/// Segments membranes into an explicit output `.labels.tif` path (or isolated sibling
/// `.membranes.labels.tif` when manual `.labels.tif` exists and `allow_overwrite_manual` is false).
pub fn segment_file_to(
    dev: &Device,
    model: &Path,
    image: &str,
    out_labels: Option<&Path>,
    pass: Pass,
    allow_overwrite_manual: bool,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> Result<FileResult> {
    let now = Instant::now();
    CANCEL.store(false, Ordering::SeqCst);
    progress("膜分割：读取", 0, 1);
    let (v, shape, px) = crate::tomo::pipeline::load(image)?;
    if shape[2] < 8 {
        bail!("膜分割需要三维断层（至少 8 层）");
    }
    if (px - 1.0).abs() < 1e-6 {
        bail!("文件里没有像素大小，无法换算到 10 Å 体素");
    }
    let net = load(model, dev)?;
    crate::live::show_section("膜分割：中间层", &v, shape, shape[2] / 2, &[]);
    let seg = segment(dev, &net, &v, shape, px as f32, pass, &mut |p| progress("膜分割", p.done, p.total))?;
    crate::live::show_section("膜分割：中间层", &v, shape, shape[2] / 2, &seg.mask);
    progress("膜分割：微管", 0, 1);
    let fils = crate::filaments::find(&v, shape, px as f32);
    let tubes = crate::filaments::mask(&fils, shape, px as f32);
    drop(v);
    progress("膜分割：囊泡", 0, 1);
    let (labels, vesicles) = write_labels_found_at(image, out_labels, shape, &seg.mask, Some(&tubes), px as f32, allow_overwrite_manual)?;
    let summary = format!("{image}.membranes.json");
    let vesicles_csv = format!("{image}.vesicles.csv");
    let mut csv = String::from("id,x_px,y_px,z_px,diameter_nm,voxels\n");
    for (i, ve) in vesicles.iter().enumerate() {
        csv += &format!("{},{:.1},{:.1},{:.1},{:.2},{}\n", i + 1, ve.center[0], ve.center[1], ve.center[2], ve.diameter, ve.voxels);
    }
    crate::artifacts::atomic_write_bytes(Path::new(&vesicles_csv), csv.as_bytes())?;
    let r = FileResult {
        image: image.into(),
        labels,
        summary: summary.clone(),
        vesicles_csv,
        pixel_a: px,
        shape,
        components: seg.components,
        voxels: seg.mask.iter().filter(|&&b| b).count(),
        vesicles,
        microtubules: fils.iter().map(|f| f.length).collect(),
        seconds: now.elapsed().as_secs_f64(),
        copies: seg.stats.copies,
        note: seg.stats.cut_short.clone(),
    };
    crate::artifacts::atomic_write_json(Path::new(&summary), &r, true)?;
    Ok(r)
}

/// `segment_file` going over the volume as `pass` says.
pub fn segment_file_pass(dev: &Device, model: &Path, image: &str, pass: Pass, progress: &(dyn Fn(&str, usize, usize) + Sync)) -> Result<FileResult> {
    segment_file_to(dev, model, image, None, pass, false, progress)
}

// ── Multi-Volume True Pyramid Membrane Inference & W-Grid Fusion (`04_final_design.md §3.3`) ──

pub const MEM_PROV_NONE: u8 = 0;
pub const MEM_PROV_BIN1_VERIFIED: u8 = 1;
pub const MEM_PROV_BIN2_VERIFIED: u8 = 2;
pub const MEM_PROV_COARSE_SUPPORTED: u8 = 3;
pub const MEM_PROV_COARSE_ONLY: u8 = 4;

/// Runs `TmvSegNet-M` / `MemBrain` on ONE scale volume without synthetic internal coarse pyramid
/// and without upsampling back to `bin1` (`CR-1`, `CR-7`).
/// Returns `(logits, grid_dims, grid_apix_a, stats)`.
#[allow(clippy::too_many_arguments)]
pub fn infer_logits_on_grid(
    dev: &Device,
    net: &Model,
    values: &[f32],
    n: [usize; 3],
    pixel_a: f32,
    pass: Pass,
    cancel: Option<&AtomicBool>,
    progress: &mut dyn FnMut(Progress),
) -> Result<(Vec<f32>, [usize; 3], f32, Stats)> {
    if values.len() != n[0] * n[1] * n[2] {
        bail!("体数据大小和尺寸不符");
    }
    if !(pixel_a.is_finite() && pixel_a > 0.5) {
        bail!("需要像素大小（Å）");
    }
    let is_tmv_seg = matches!(net, Model::TmvSegM(_));
    let use_native_tmv = is_tmv_seg && (9.0..=16.5).contains(&pixel_a);
    let (mean, std) = exact_stats(values);
    let norm: Vec<f32> = values
        .par_iter()
        .map(|&x| if x.is_finite() { (x - mean) / std } else { 0.0 })
        .collect();
    check_cancel_with(cancel)?;
    if use_native_tmv {
        let (logits, stats) =
            score_patches_with_cancel(dev, net, &norm, n, pass, net.window(), cancel, progress)?;
        return Ok((logits, n, pixel_a, stats));
    }
    let m = grid_at(n, pixel_a);
    if m.iter().any(|&k| k < 8) {
        bail!("体积太小：按 10 Å 体素算每边不到 8 个");
    }
    let small = resample(&norm, n, m);
    drop(norm);
    let (m2, s2) = exact_stats(&small);
    let small: Vec<f32> = small.into_par_iter().map(|x| (x - m2) / s2).collect();
    check_cancel_with(cancel)?;
    let (logits, stats) =
        score_patches_with_cancel(dev, net, &small, m, pass, net.window(), cancel, progress)?;
    let eff_apix = ((n[0] as f32 * pixel_a / m[0] as f32)
        + (n[1] as f32 * pixel_a / m[1] as f32)
        + (n[2] as f32 * pixel_a / m[2] as f32))
        / 3.0;
    Ok((logits, m, eff_apix, stats))
}

/// Runs `infer_logits_on_grid` directly from a `SlabSource` by streaming Z-slabs onto the
/// canonical 10 Å grid `m = grid_at(n, pixel_a)` without loading full `bin1` into RAM (`CR-7`).
#[allow(clippy::too_many_arguments)]
pub fn infer_logits_from_slab_source(
    dev: &Device,
    net: &Model,
    src: &crate::autoseg::scale_stack::SlabSource,
    pixel_a: f32,
    bright_density: bool,
    pass: Pass,
    cancel: Option<&AtomicBool>,
    progress: &mut dyn FnMut(Progress),
) -> Result<(Vec<f32>, [usize; 3], f32, Stats)> {
    let n = src.dims();
    let m = grid_at(n, pixel_a);
    if m.iter().any(|&k| k < 8) {
        bail!("体积太小：按 10 Å 体素算每边不到 8 个");
    }
    let mut small = src.resample_box_streamed(m)?;
    if bright_density {
        small.par_iter_mut().for_each(|v| {
            *v = if v.is_finite() { -*v } else { 0.0 };
        });
    }
    let (m2, s2) = exact_stats(&small);
    small.par_iter_mut().for_each(|x| {
        *x = if x.is_finite() { (*x - m2) / s2 } else { 0.0 };
    });
    check_cancel_with(cancel)?;
    let (logits, stats) =
        score_patches_with_cancel(dev, net, &small, m, pass, net.window(), cancel, progress)?;
    let eff_apix = ((n[0] as f32 * pixel_a / m[0] as f32)
        + (n[1] as f32 * pixel_a / m[1] as f32)
        + (n[2] as f32 * pixel_a / m[2] as f32))
        / 3.0;
    Ok((logits, m, eff_apix, stats))
}

/// Resamples a logit volume from `src_affine` onto `dst_affine` using exact face-coordinate
/// mapping (`CR-3`: valid face domain `0 <= q < n_src`, clamped inside domain, `-10.0` outside).
pub fn resample_logits_world(
    src: &[f32],
    src_affine: &crate::autoseg::grid::VolumeAffine,
    dst_affine: &crate::autoseg::grid::VolumeAffine,
) -> Vec<f32> {
    let [dx, dy, dz] = dst_affine.dims;
    let [sx, sy, sz] = src_affine.dims;
    let map_x: Vec<Option<f64>> = (0..dx)
        .map(|i| {
            crate::autoseg::scale_stack::fine_to_coarse_coord(
                i as f64,
                dst_affine.origin_a[0] as f64,
                dst_affine.spacing_a[0] as f64,
                src_affine.origin_a[0] as f64,
                src_affine.spacing_a[0] as f64,
                sx,
            )
        })
        .collect();
    let map_y: Vec<Option<f64>> = (0..dy)
        .map(|i| {
            crate::autoseg::scale_stack::fine_to_coarse_coord(
                i as f64,
                dst_affine.origin_a[1] as f64,
                dst_affine.spacing_a[1] as f64,
                src_affine.origin_a[1] as f64,
                src_affine.spacing_a[1] as f64,
                sy,
            )
        })
        .collect();
    let map_z: Vec<Option<f64>> = (0..dz)
        .map(|i| {
            crate::autoseg::scale_stack::fine_to_coarse_coord(
                i as f64,
                dst_affine.origin_a[2] as f64,
                dst_affine.spacing_a[2] as f64,
                src_affine.origin_a[2] as f64,
                src_affine.spacing_a[2] as f64,
                sz,
            )
        })
        .collect();
    let mut out = vec![-10.0f32; dx * dy * dz];
    out.par_chunks_mut(dx * dy).enumerate().for_each(|(z, plane)| {
        let Some(uz) = map_z[z] else { return };
        for y in 0..dy {
            let Some(uy) = map_y[y] else { continue };
            let row = y * dx;
            for x in 0..dx {
                let Some(ux) = map_x[x] else { continue };
                if let Some(v) = sample_trilinear_opt(src, [sx, sy, sz], ux as f32, uy as f32, uz as f32) {
                    plane[row + x] = v;
                }
            }
        }
    });
    out
}

/// Fused multi-volume membrane output on the canonical 10 Å working grid `W`.
pub struct MultiScaleMembraneGrid {
    pub w_dims: [usize; 3],
    pub w_apix_a: f32,
    pub logits_w: Vec<f32>,
    pub mask_w: Vec<bool>,
    pub prov_w: Vec<u8>,
    pub components: usize,
    pub coarse_only_voxels: usize,
}

/// Multi-volume membrane fusion on canonical 10 Å working grid `W` (`04_final_design.md §3.3`):
/// - `l1_w`: optional target `bin1` logits on `W`.
/// - `l2_w`: optional external `bin2` OctaWedge logits on `W`.
/// - `l4_w`: optional external `bin4` OctaWedge logits resampled onto `W`.
///
/// Key hardened invariants (`CR-1`, `CR-10`):
/// 1. `l1_w` and `l2_w` are peer high-res measurements on `W`: `l1_w` NEVER deletes a verified `l2_w`
///    wall merely from noise; ONLY an explicit `is_cleft_sandwiched(l1_w)` cleft detection vetoes it.
/// 2. `l4_w` performs ONE single ridge-crest fold into `F_hi`:
///    - `prov = 3` (`CoarseSupported`): crest snaps to fine ridge within ±1.5 nm where `F_hi >= -0.75`
///      and not cleft-sandwiched.
///    - `prov = 4` (`CoarseOnly` Z-cap): only where `|n_z| >= cos(35°)`, not cleft-sandwiched,
///      geodesically attached within `<= 40 nm` to a verified component (`>= 500 nm²`), patch area
///      `<= 0.35 × attached_area`, and rim contact `>= 50%`, painted at fixed 5 nm wall thickness.
pub fn fuse_multiscale_membrane_logits(
    l1_w: Option<&[f32]>,
    l2_w: Option<&[f32]>,
    l4_w: Option<&[f32]>,
    w_dims: [usize; 3],
    w_apix_a: f32,
) -> MultiScaleMembraneGrid {
    let [nx, ny, nz] = w_dims;
    let total = nx * ny * nz;
    let apix_nm = (w_apix_a * 0.1).max(0.05);
    let inv_a = 1.0 / apix_nm;

    // Step A: Construct peer high-res base `f_hi` and discrete `prov` (`CR-1`)
    let mut f_hi = vec![-10.0f32; total];
    let mut prov = vec![MEM_PROV_NONE; total];

    match (l1_w, l2_w) {
        (Some(l1), Some(l2)) => {
            // Smooth `l2` lightly for clean normals when checking `is_cleft_sandwiched(l1)`
            let sig = [(1.6 * inv_a).clamp(0.8, 3.5) as f64; 3];
            let l2_cl: Vec<f32> = l2.par_iter().map(|&v| v.clamp(-6.0, 6.0)).collect();
            let l2_sm = crate::autoseg::scale_space::gauss3_aniso(&l2_cl, w_dims, sig);
            drop(l2_cl);

            f_hi.par_chunks_mut(nx * ny)
                .zip(prov.par_chunks_mut(nx * ny))
                .enumerate()
                .for_each(|(z, (fp, pp))| {
                    for y in 0..ny {
                        let row = y * nx;
                        for x in 0..nx {
                            let i = (z * ny + y) * nx + x;
                            let v1 = l1[i];
                            let v2 = l2[i];
                            if v1 > 0.0 {
                                fp[row + x] = v1.max(v2);
                                pp[row + x] = MEM_PROV_BIN1_VERIFIED;
                            } else if v2 > 0.0 {
                                let n2 = sheet_normal_from_hessian(&l2_sm, w_dims, x, y, z, apix_nm)
                                    .unwrap_or([0.0, 0.0, 1.0]);
                                if is_cleft_sandwiched(l1, w_dims, x as f32, y as f32, z as f32, n2, apix_nm) {
                                    fp[row + x] = v1;
                                    pp[row + x] = MEM_PROV_NONE;
                                } else {
                                    fp[row + x] = v2;
                                    pp[row + x] = MEM_PROV_BIN2_VERIFIED;
                                }
                            } else {
                                fp[row + x] = v1.max(v2);
                                pp[row + x] = MEM_PROV_NONE;
                            }
                        }
                    }
                });
        }
        (Some(l1), None) => {
            f_hi.copy_from_slice(l1);
            for i in 0..total {
                if l1[i] > 0.0 {
                    prov[i] = MEM_PROV_BIN1_VERIFIED;
                }
            }
        }
        (None, Some(l2)) => {
            f_hi.copy_from_slice(l2);
            for i in 0..total {
                if l2[i] > 0.0 {
                    prov[i] = MEM_PROV_BIN2_VERIFIED;
                }
            }
        }
        (None, None) => {
            return MultiScaleMembraneGrid {
                w_dims,
                w_apix_a,
                logits_w: f_hi,
                mask_w: vec![false; total],
                prov_w: prov,
                components: 0,
                coarse_only_voxels: 0,
            };
        }
    }

    // Step B: Single ridge-crest fold of true coarse `L4` into `f_hi` (`CR-1`, `CR-10`)
    let mut fused = f_hi.clone();
    let mut coarse_supported = vec![false; total];
    let mut coarse_only_mask = vec![false; total];

    if let Some(lc) = l4_w {
        if lc.par_iter().any(|&v| v >= 1.0) {
            let sig_c = [(1.8 * inv_a).clamp(0.8, 4.0) as f64; 3];
            let lc_cl: Vec<f32> = lc.par_iter().map(|&v| v.clamp(-6.0, 6.0)).collect();
            let c_smooth = crate::autoseg::scale_space::gauss3_aniso(&lc_cl, w_dims, sig_c);
            drop(lc_cl);

            // Classify coarse ridge crests into Branch 1 (`CoarseSupported`) vs Branch 2 (`CoarseOnly` Z-cap candidates)
            let crests: Vec<(usize, [f32; 3], bool)> = (1..nz.saturating_sub(1))
                .into_par_iter()
                .flat_map_iter(|z| {
                    let mut local = Vec::new();
                    for y in 1..ny.saturating_sub(1) {
                        let row = (z * ny + y) * nx;
                        for x in 1..nx.saturating_sub(1) {
                            let i = row + x;
                            if lc[i] < 1.0 || prov[i] != MEM_PROV_NONE {
                                continue;
                            }
                            let Some(nc) = sheet_normal_from_hessian(&c_smooth, w_dims, x, y, z, apix_nm) else {
                                continue;
                            };
                            let (xf, yf, zf) = (x as f32, y as f32, z as f32);
                            let mut is_ridge = true;
                            for &s_nm in &[1.5f32, 3.0] {
                                let d = s_nm * inv_a;
                                let vp = sample_trilinear_opt(&c_smooth, w_dims, xf + d * nc[0], yf + d * nc[1], zf + d * nc[2])
                                    .unwrap_or(f32::NEG_INFINITY);
                                let vn = sample_trilinear_opt(&c_smooth, w_dims, xf - d * nc[0], yf - d * nc[1], zf - d * nc[2])
                                    .unwrap_or(f32::NEG_INFINITY);
                                if c_smooth[i] + 1e-4 < vp || c_smooth[i] + 1e-4 < vn {
                                    is_ridge = false;
                                    break;
                                }
                            }
                            if !is_ridge {
                                continue;
                            }
                            if is_cleft_sandwiched(&f_hi, w_dims, xf, yf, zf, nc, apix_nm) {
                                continue;
                            }
                            // Check if fine layer has weak ridge support within ±1.5 nm along ±nc
                            let mut best_f = f_hi[i];
                            let mut best_idx = i;
                            for &s_nm in &[-1.5f32, -0.75, 0.75, 1.5] {
                                let d = s_nm * inv_a;
                                let qx = (xf + d * nc[0]).round() as isize;
                                let qy = (yf + d * nc[1]).round() as isize;
                                let qz = (zf + d * nc[2]).round() as isize;
                                if qx >= 1 && qx + 1 < nx as isize && qy >= 1 && qy + 1 < ny as isize && qz >= 1 && qz + 1 < nz as isize {
                                    let qi = (qz as usize * ny + qy as usize) * nx + qx as usize;
                                    if f_hi[qi] > best_f {
                                        best_f = f_hi[qi];
                                        best_idx = qi;
                                    }
                                }
                            }
                            if best_f >= -0.75 {
                                local.push((best_idx, nc, true));
                            } else if nc[2].abs() >= 0.819 {
                                // cos(35 deg) = 0.81915: missing-wedge Z-cap candidate!
                                local.push((i, nc, false));
                            }
                        }
                    }
                    local
                })
                .collect();

            // Paint Branch 1 (`CoarseSupported`, thin ±2.0 nm band)
            let mut zcap_crest_cand = vec![false; total];
            let mut zcap_normals: Vec<(usize, [f32; 3])> = Vec::new();
            let half_w_nm = 2.0f32;
            let r_vox = (half_w_nm * inv_a).ceil().clamp(1.0, 3.0) as isize;
            for (ci, nc, is_supported) in crests {
                if !is_supported {
                    zcap_crest_cand[ci] = true;
                    zcap_normals.push((ci, nc));
                    continue;
                }
                let cz = ci / (nx * ny);
                let rem = ci % (nx * ny);
                let cy = rem / nx;
                let cx = rem % nx;
                for dz in -r_vox..=r_vox {
                    let zz = cz as isize + dz;
                    if zz < 0 || zz >= nz as isize { continue; }
                    for dy in -r_vox..=r_vox {
                        let yy = cy as isize + dy;
                        if yy < 0 || yy >= ny as isize { continue; }
                        for dx in -r_vox..=r_vox {
                            let xx = cx as isize + dx;
                            if xx < 0 || xx >= nx as isize { continue; }
                            let d_nm = [dx as f32 * apix_nm, dy as f32 * apix_nm, dz as f32 * apix_nm];
                            let dn = (d_nm[0] * nc[0] + d_nm[1] * nc[1] + d_nm[2] * nc[2]).abs();
                            let d2 = d_nm[0] * d_nm[0] + d_nm[1] * d_nm[1] + d_nm[2] * d_nm[2];
                            let dt2 = (d2 - dn * dn).max(0.0);
                            if dn > half_w_nm || dt2 > (1.5 * apix_nm).powi(2) {
                                continue;
                            }
                            let j = (zz as usize * ny + yy as usize) * nx + xx as usize;
                            if lc[j] <= 0.0 || prov[j] != MEM_PROV_NONE || coarse_supported[j] {
                                continue;
                            }
                            if is_cleft_sandwiched(&f_hi, w_dims, xx as f32, yy as f32, zz as f32, nc, apix_nm) {
                                continue;
                            }
                            coarse_supported[j] = true;
                            prov[j] = MEM_PROV_COARSE_SUPPORTED;
                            fused[j] = fused[j].max(lc[j] - 0.35);
                        }
                    }
                }
            }

            // Evaluate Branch 2 (`CoarseOnly` Z-caps, hardened CR-10 rule):
            // Must attach to a verified component (>= 500 nm²), geodesic dist <= 40 nm,
            // patch crest area <= 0.35 * attached verified area, AND rim contact >= 50%!
            if !zcap_normals.is_empty() {
                // Label verified 26-CC on `prov in {1,2,3}`
                let mut v_comp = vec![0u32; total];
                let mut comp_voxels: Vec<usize> = vec![0]; // 1-indexed
                let mut stack = Vec::new();
                for start in 0..total {
                    if prov[start] == MEM_PROV_NONE || v_comp[start] != 0 {
                        continue;
                    }
                    let cid = comp_voxels.len() as u32;
                    let mut cnt = 0usize;
                    v_comp[start] = cid;
                    stack.push(start);
                    while let Some(u) = stack.pop() {
                        cnt += 1;
                        let z = u / (nx * ny);
                        let rem = u % (nx * ny);
                        let y = rem / nx;
                        let x = rem % nx;
                        for dz in -1isize..=1 {
                            let zz = z as isize + dz;
                            if zz < 0 || zz >= nz as isize { continue; }
                            for dy in -1isize..=1 {
                                let yy = y as isize + dy;
                                if yy < 0 || yy >= ny as isize { continue; }
                                for dx in -1isize..=1 {
                                    if dx == 0 && dy == 0 && dz == 0 { continue; }
                                    let xx = x as isize + dx;
                                    if xx < 0 || xx >= nx as isize { continue; }
                                    let j = (zz as usize * ny + yy as usize) * nx + xx as usize;
                                    if prov[j] != MEM_PROV_NONE && v_comp[j] == 0 {
                                        v_comp[j] = cid;
                                        stack.push(j);
                                    }
                                }
                            }
                        }
                    }
                    comp_voxels.push(cnt);
                }

                // Multi-source geodesic BFS across `zcap_crest_cand` from verified walls up to 40 nm
                let min_comp_vox = (500.0 / (apix_nm * apix_nm)).round().max(16.0) as usize;
                let max_geo_nm = 40.0f32;
                let mut z_dist = vec![f32::INFINITY; total];
                let mut z_owner = vec![0u32; total];
                let mut z_touch_verified = vec![false; total];
                let mut q = std::collections::VecDeque::new();

                for &(ci, _) in &zcap_normals {
                    let z = ci / (nx * ny);
                    let rem = ci % (nx * ny);
                    let y = rem / nx;
                    let x = rem % nx;
                    // Check if adjacent (within 2 voxels) to a qualifying verified component
                    let mut best_cid = 0u32;
                    'nbr: for dz in -2isize..=2 {
                        let zz = z as isize + dz;
                        if zz < 0 || zz >= nz as isize { continue; }
                        for dy in -2isize..=2 {
                            let yy = y as isize + dy;
                            if yy < 0 || yy >= ny as isize { continue; }
                            for dx in -2isize..=2 {
                                let xx = x as isize + dx;
                                if xx < 0 || xx >= nx as isize { continue; }
                                let j = (zz as usize * ny + yy as usize) * nx + xx as usize;
                                let cid = v_comp[j];
                                if cid != 0 && comp_voxels[cid as usize] >= min_comp_vox {
                                    best_cid = cid;
                                    break 'nbr;
                                }
                            }
                        }
                    }
                    if best_cid != 0 {
                        z_dist[ci] = apix_nm;
                        z_owner[ci] = best_cid;
                        z_touch_verified[ci] = true;
                        q.push_back(ci);
                    }
                }

                while let Some(u) = q.pop_front() {
                    let du = z_dist[u];
                    let owner = z_owner[u];
                    let z = u / (nx * ny);
                    let rem = u % (nx * ny);
                    let y = rem / nx;
                    let x = rem % nx;
                    for dz in -1isize..=1 {
                        let zz = z as isize + dz;
                        if zz < 0 || zz >= nz as isize { continue; }
                        for dy in -1isize..=1 {
                            let yy = y as isize + dy;
                            if yy < 0 || yy >= ny as isize { continue; }
                            for dx in -1isize..=1 {
                                if dx == 0 && dy == 0 && dz == 0 { continue; }
                                let xx = x as isize + dx;
                                if xx < 0 || xx >= nx as isize { continue; }
                                let j = (zz as usize * ny + yy as usize) * nx + xx as usize;
                                if !zcap_crest_cand[j] {
                                    continue;
                                }
                                let step = ((dx * dx + dy * dy + dz * dz) as f32).sqrt() * apix_nm;
                                let nd = du + step;
                                if nd <= max_geo_nm && nd + 1e-4 < z_dist[j] {
                                    z_dist[j] = nd;
                                    z_owner[j] = owner;
                                    q.push_back(j);
                                }
                            }
                        }
                    }
                }

                // Group reached Z-cap crests into connected patches and check `area <= 0.35 * attached` & `rim >= 50%`
                let mut seen_p = vec![false; total];
                let mut accepted_crest = vec![false; total];
                for &(start, _) in &zcap_normals {
                    if z_owner[start] == 0 || seen_p[start] {
                        continue;
                    }
                    let owner = z_owner[start];
                    let mut patch = Vec::new();
                    seen_p[start] = true;
                    stack.push(start);
                    while let Some(u) = stack.pop() {
                        patch.push(u);
                        let z = u / (nx * ny);
                        let rem = u % (nx * ny);
                        let y = rem / nx;
                        let x = rem % nx;
                        for dz in -1isize..=1 {
                            let zz = z as isize + dz;
                            if zz < 0 || zz >= nz as isize { continue; }
                            for dy in -1isize..=1 {
                                let yy = y as isize + dy;
                                if yy < 0 || yy >= ny as isize { continue; }
                                for dx in -1isize..=1 {
                                    if dx == 0 && dy == 0 && dz == 0 { continue; }
                                    let xx = x as isize + dx;
                                    if xx < 0 || xx >= nx as isize { continue; }
                                    let j = (zz as usize * ny + yy as usize) * nx + xx as usize;
                                    if z_owner[j] == owner && !seen_p[j] {
                                        seen_p[j] = true;
                                        stack.push(j);
                                    }
                                }
                            }
                        }
                    }
                    // Approximate surface area ratio (crest voxels vs verified component voxels / ~3 wall thickness)
                    let attached_surf_approx = (comp_voxels[owner as usize] as f32 / 3.0).max(1.0);
                    if (patch.len() as f32) > 0.35 * attached_surf_approx {
                        continue;
                    }
                    // Boundary rim contact check: among boundary crest voxels of this patch (fewer than 8
                    // in-plane patch neighbors), require >= 50% touching verified walls!
                    let mut bnd_tot = 0usize;
                    let mut bnd_touch = 0usize;
                    for &u in &patch {
                        let z = u / (nx * ny);
                        let rem = u % (nx * ny);
                        let y = rem / nx;
                        let x = rem % nx;
                        let mut p_nbr = 0usize;
                        for dy in -1isize..=1 {
                            let yy = y as isize + dy;
                            if yy < 0 || yy >= ny as isize { continue; }
                            for dx in -1isize..=1 {
                                if dx == 0 && dy == 0 { continue; }
                                let xx = x as isize + dx;
                                if xx < 0 || xx >= nx as isize { continue; }
                                let mut found = false;
                                for dz in -1isize..=1 {
                                    let zz = z as isize + dz;
                                    if zz < 0 || zz >= nz as isize { continue; }
                                    let j = (zz as usize * ny + yy as usize) * nx + xx as usize;
                                    if z_owner[j] == owner {
                                        found = true;
                                        break;
                                    }
                                }
                                if found {
                                    p_nbr += 1;
                                }
                            }
                        }
                        if p_nbr < 7 {
                            bnd_tot += 1;
                            if z_touch_verified[u] {
                                bnd_touch += 1;
                            }
                        }
                    }
                    let rim_frac = if bnd_tot > 0 { bnd_touch as f32 / bnd_tot as f32 } else { 0.0 };
                    if rim_frac >= 0.50 {
                        for u in patch {
                            accepted_crest[u] = true;
                        }
                    }
                }

                // Paint accepted CoarseOnly Z-caps at fixed nominal 5 nm thickness (±2.5 nm along normal)
                let cap_half_nm = 2.5f32;
                let r_cap = (cap_half_nm * inv_a).ceil().clamp(1.0, 3.0) as isize;
                for (ci, nc) in zcap_normals {
                    if !accepted_crest[ci] {
                        continue;
                    }
                    let cz = ci / (nx * ny);
                    let rem = ci % (nx * ny);
                    let cy = rem / nx;
                    let cx = rem % nx;
                    for dz in -r_cap..=r_cap {
                        let zz = cz as isize + dz;
                        if zz < 0 || zz >= nz as isize { continue; }
                        for dy in -r_cap..=r_cap {
                            let yy = cy as isize + dy;
                            if yy < 0 || yy >= ny as isize { continue; }
                            for dx in -r_cap..=r_cap {
                                let xx = cx as isize + dx;
                                if xx < 0 || xx >= nx as isize { continue; }
                                let d_nm = [dx as f32 * apix_nm, dy as f32 * apix_nm, dz as f32 * apix_nm];
                                let dn = (d_nm[0] * nc[0] + d_nm[1] * nc[1] + d_nm[2] * nc[2]).abs();
                                let d2 = d_nm[0] * d_nm[0] + d_nm[1] * d_nm[1] + d_nm[2] * d_nm[2];
                                let dt2 = (d2 - dn * dn).max(0.0);
                                if dn > cap_half_nm || dt2 > (1.2 * apix_nm).powi(2) {
                                    continue;
                                }
                                let j = (zz as usize * ny + yy as usize) * nx + xx as usize;
                                if prov[j] == MEM_PROV_NONE {
                                    coarse_only_mask[j] = true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Step C: Global sheet-constrained geodesic recovery + 26-CC cleanup on `W` (`prov in {1,2,3}` only!)
    let mut ver_mask = recover_sheet_geodesic(&fused, w_dims, w_apix_a, 0.0, -0.75, 6.0, 1.5);
    for i in 0..total {
        if coarse_supported[i] {
            ver_mask[i] = true;
        }
    }
    let min_vox = (MIN_NM3 / (w_apix_a / 10.0).powi(3)).round().max(1.0) as usize;
    let (ver_clean, components) = clean(&ver_mask, w_dims, min_vox);

    let mut mask_w = vec![false; total];
    let mut prov_w = vec![MEM_PROV_NONE; total];
    let mut coarse_only_voxels = 0usize;
    for i in 0..total {
        if ver_clean[i] {
            mask_w[i] = true;
            prov_w[i] = if prov[i] != MEM_PROV_NONE {
                prov[i]
            } else {
                MEM_PROV_COARSE_SUPPORTED
            };
        } else if coarse_only_mask[i] {
            mask_w[i] = true;
            prov_w[i] = MEM_PROV_COARSE_ONLY;
            fused[i] = fused[i].max(0.35);
            coarse_only_voxels += 1;
        }
    }

    MultiScaleMembraneGrid {
        w_dims,
        w_apix_a,
        logits_w: fused,
        mask_w,
        prov_w,
        components,
        coarse_only_voxels,
    }
}

/// Maps a fused 10 Å `MultiScaleMembraneGrid` onto native target dims `target_dims`:
/// - For `bin2` (`> 6.0 Å/px`): fast trilinear `logits_w` + strict nearest-neighbor discrete `prov_w`.
/// - For `bin1` (`<= 6.0 Å/px`): XY-tiled (`512×512×32`, halo 8) narrow-band `±3 nm` edge sharpening
///   against streamed `SlabSource` `bin1` density (eliminating full-`bin1` `f32` logit OOM & staircase!).
///
/// Returns `(full_mask, discrete_prov)` on `target_dims`.
pub fn refine_membrane_to_target_grid(
    grid: &MultiScaleMembraneGrid,
    target_src: &crate::autoseg::scale_stack::SlabSource,
    target_apix_a: [f32; 3],
    bright_density: bool,
    target_med_sd: (f32, f32),
) -> Result<(Vec<bool>, Vec<u8>)> {
    let [nx, ny, nz] = target_src.dims();
    let [wx, wy, wz] = grid.w_dims;
    let total = nx * ny * nz;
    let mean_px = (target_apix_a[0] + target_apix_a[1] + target_apix_a[2]) / 3.0;
    let mut out_mask = vec![false; total];
    let mut out_prov = vec![MEM_PROV_NONE; total];

    let sx = wx as f32 / nx as f32;
    let sy = wy as f32 / ny as f32;
    let sz = wz as f32 / nz as f32;

    // Fast path for non-bin1 (`> 6.0 Å/px`): no XY-tile density sharpening needed
    if mean_px > 6.0 {
        out_mask
            .par_chunks_mut(nx * ny)
            .zip(out_prov.par_chunks_mut(nx * ny))
            .enumerate()
            .for_each(|(z, (mp, pp))| {
                let fz = ((z as f32 + 0.5) * sz - 0.5).clamp(0.0, (wz - 1) as f32);
                let iz = (fz.round() as usize).min(wz - 1);
                for y in 0..ny {
                    let fy = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, (wy - 1) as f32);
                    let iy = (fy.round() as usize).min(wy - 1);
                    let row = y * nx;
                    for x in 0..nx {
                        let fx = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, (wx - 1) as f32);
                        let ix = (fx.round() as usize).min(wx - 1);
                        let wi = (iz * wy + iy) * wx + ix;
                        let p = grid.prov_w[wi];
                        if p != MEM_PROV_NONE {
                            let lv = sample_trilinear_opt(&grid.logits_w, grid.w_dims, fx, fy, fz)
                                .unwrap_or(grid.logits_w[wi]);
                            if p == MEM_PROV_COARSE_ONLY || lv > 0.0 || grid.mask_w[wi] {
                                mp[row + x] = true;
                                pp[row + x] = p;
                            }
                        }
                    }
                }
            });
        return Ok((out_mask, out_prov));
    }

    // `bin1` (`<= 6.0 Å/px`): XY-tiled (`512×512×32`, halo 8) narrow-band `±3 nm` edge sharpening (`CR-7`)
    let (med, sd) = target_med_sd;
    let sign = if bright_density { 1.0f32 } else { -1.0f32 };
    let inv_sd = 1.0 / sd.max(1e-6);
    let apix_nm = [
        target_apix_a[0] * 0.1,
        target_apix_a[1] * 0.1,
        target_apix_a[2] * 0.1,
    ];
    let sig_tile = [
        (1.4 / apix_nm[0].max(0.05)).clamp(1.0, 4.5) as f64,
        (1.4 / apix_nm[1].max(0.05)).clamp(1.0, 4.5) as f64,
        (1.4 / apix_nm[2].max(0.05)).clamp(1.0, 4.5) as f64,
    ];

    const TILE_XY: usize = 512;
    const TILE_Z: usize = 32;
    const HALO: usize = 8;

    let mut z0 = 0usize;
    while z0 < nz {
        let z1 = (z0 + TILE_Z).min(nz);
        let mut y0 = 0usize;
        while y0 < ny {
            let y1 = (y0 + TILE_XY).min(ny);
            let mut x0 = 0usize;
            while x0 < nx {
                let x1 = (x0 + TILE_XY).min(nx);
                // Quick skip if `W` has ZERO active membrane voxels inside this tile's padded bbox
                let wx0 = (((x0.saturating_sub(HALO)) as f32) * sx).floor().max(0.0) as usize;
                let wy0 = (((y0.saturating_sub(HALO)) as f32) * sy).floor().max(0.0) as usize;
                let wz0 = (((z0.saturating_sub(HALO)) as f32) * sz).floor().max(0.0) as usize;
                let wx1 = (((x1 + HALO) as f32) * sx).ceil().min(wx as f32) as usize;
                let wy1 = (((y1 + HALO) as f32) * sy).ceil().min(wy as f32) as usize;
                let wz1 = (((z1 + HALO) as f32) * sz).ceil().min(wz as f32) as usize;
                let mut any_mem = false;
                'chk: for wz_i in wz0..wz1 {
                    for wy_i in wy0..wy1 {
                        let base = (wz_i * wy + wy_i) * wx;
                        for wx_i in wx0..wx1 {
                            if grid.mask_w[base + wx_i] {
                                any_mem = true;
                                break 'chk;
                            }
                        }
                    }
                }
                if !any_mem {
                    x0 = x1;
                    continue;
                }

                // Read padded tile from `SlabSource` (~48 MB max!) and lightly smooth for sharp bilayer edge
                let rx0 = x0.saturating_sub(HALO);
                let ry0 = y0.saturating_sub(HALO);
                let rz0 = z0.saturating_sub(HALO);
                let rx1 = (x1 + HALO).min(nx);
                let ry1 = (y1 + HALO).min(ny);
                let rz1 = (z1 + HALO).min(nz);
                let rdims = [rx1 - rx0, ry1 - ry0, rz1 - rz0];
                let mut tile = target_src.read_box_xyz([rx0, ry0, rz0], rdims)?;
                tile.par_iter_mut().for_each(|v| {
                    *v = if v.is_finite() {
                        (sign * (*v - med) * inv_sd).clamp(-4.5, 4.5)
                    } else {
                        0.0
                    };
                });
                let sm = crate::autoseg::scale_space::gauss3_aniso(&tile, rdims, sig_tile);
                drop(tile);

                // Narrow-band boundary refinement inside `[x0..x1, y0..y1, z0..z1]`
                let tw = x1 - x0;
                let th = y1 - y0;
                let td = z1 - z0;
                let mut sub_m = vec![false; tw * th * td];
                let mut sub_p = vec![MEM_PROV_NONE; tw * th * td];
                sub_m
                    .par_chunks_mut(tw * th)
                    .zip(sub_p.par_chunks_mut(tw * th))
                    .enumerate()
                    .for_each(|(dz, (mp, pp))| {
                        let gz = z0 + dz;
                        let fz = ((gz as f32 + 0.5) * sz - 0.5).clamp(0.0, (wz - 1) as f32);
                        let iz = (fz.round() as usize).min(wz - 1);
                        let lz = gz - rz0;
                        for dy in 0..th {
                            let gy = y0 + dy;
                            let fy = ((gy as f32 + 0.5) * sy - 0.5).clamp(0.0, (wy - 1) as f32);
                            let iy = (fy.round() as usize).min(wy - 1);
                            let ly = gy - ry0;
                            let row_d = dy * tw;
                            for dx in 0..tw {
                                let gx = x0 + dx;
                                let fx = ((gx as f32 + 0.5) * sx - 0.5).clamp(0.0, (wx - 1) as f32);
                                let ix = (fx.round() as usize).min(wx - 1);
                                let wi = (iz * wy + iy) * wx + ix;
                                let p_near = grid.prov_w[wi];
                                let lv = sample_trilinear_opt(&grid.logits_w, grid.w_dims, fx, fy, fz)
                                    .unwrap_or(grid.logits_w[wi]);
                                if p_near == MEM_PROV_COARSE_ONLY {
                                    // CoarseOnly keeps exact 5 nm wall without bin1 noise erosion
                                    mp[row_d + dx] = true;
                                    pp[row_d + dx] = MEM_PROV_COARSE_ONLY;
                                } else if lv > 0.55 && grid.mask_w[wi] {
                                    mp[row_d + dx] = true;
                                    pp[row_d + dx] = if p_near != MEM_PROV_NONE {
                                        p_near
                                    } else {
                                        MEM_PROV_COARSE_SUPPORTED
                                    };
                                } else if (-0.35..=0.55).contains(&lv) {
                                    // Narrow-band boundary shell (±3 nm): refine zero-crossing by bin1 bilayer density!
                                    let lx = gx - rx0;
                                    let d1 = sm[(lz * rdims[1] + ly) * rdims[0] + lx];
                                    let adj = lv + 0.25 * (d1 - 0.5).clamp(-1.5, 1.5);
                                    if adj > 0.0 {
                                        // Must touch an active W mask neighbor (prevents stray speckle)
                                        let mut near_p = p_near;
                                        if near_p == MEM_PROV_NONE {
                                            'nb: for oz in iz.saturating_sub(1)..=(iz + 1).min(wz - 1) {
                                                for oy in iy.saturating_sub(1)..=(iy + 1).min(wy - 1) {
                                                    for ox in ix.saturating_sub(1)..=(ix + 1).min(wx - 1) {
                                                        let np = grid.prov_w[(oz * wy + oy) * wx + ox];
                                                        if np != MEM_PROV_NONE && np != MEM_PROV_COARSE_ONLY {
                                                            near_p = np;
                                                            break 'nb;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        if near_p != MEM_PROV_NONE && near_p != MEM_PROV_COARSE_ONLY {
                                            mp[row_d + dx] = true;
                                            pp[row_d + dx] = near_p;
                                        }
                                    }
                                }
                            }
                        }
                    });
                for dz in 0..td {
                    let gz = z0 + dz;
                    for dy in 0..th {
                        let gy = y0 + dy;
                        let dst = (gz * ny + gy) * nx + x0;
                        let src_o = (dz * th + dy) * tw;
                        out_mask[dst..dst + tw].copy_from_slice(&sub_m[src_o..src_o + tw]);
                        out_prov[dst..dst + tw].copy_from_slice(&sub_p[src_o..src_o + tw]);
                    }
                }
                x0 = x1;
            }
            y0 = y1;
        }
        z0 = z1;
    }
    Ok((out_mask, out_prov))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_output_empty_prediction_is_loadable() {
        let dir = tempfile::tempdir().unwrap();
        let image = dir.path().join("empty.mrc");
        let path = write_labels(image.to_str().unwrap(), [9, 7, 5], &[false; 315], None, 10.0).unwrap();
        let labels = crate::labels::Labels::load(Path::new(&path), 9, 7, 5)
            .expect("the returned label path must contain a readable stack even without detections");
        assert!(labels.is_empty());
        assert!(crate::labels::Labels::load(Path::new(&path), 9, 7, 6).is_err(), "the stack must have exactly five slices");
    }

    #[test]
    fn file_output_empty_prediction_preserves_existing_labels() {
        let dir = tempfile::tempdir().unwrap();
        let image = dir.path().join("annotated.mrc");
        let mut existing = crate::labels::Labels::new(9, 7, 5);
        let mut annotation = [false; 315];
        annotation[314] = true;
        existing.apply_volume_mask(&annotation, 1234, 0);
        let path = crate::labels::labels_path(image.to_str().unwrap(), 0);
        existing.save(Path::new(&path)).unwrap();

        let path = write_labels(image.to_str().unwrap(), [9, 7, 5], &[false; 315], None, 10.0).unwrap();
        let labels = crate::labels::Labels::load(Path::new(&path), 9, 7, 5).unwrap();
        assert_eq!(labels.get(8, 6, 4), 1234);
        assert_eq!(labels.counts(), existing.counts());
    }

    #[test]
    fn window_failure_is_an_error_before_results_are_used() {
        let failed = read_window(|| bail!("device lost during Metal command"));
        assert!(format!("{:#}", failed.unwrap_err()).contains("device lost"));
        let panicked = read_window(|| panic!("failed GPU launch"));
        assert!(format!("{:#}", panicked.unwrap_err()).contains("failed GPU launch"));
        assert!(read_window(|| Ok(TensorData::new(vec![f32::NAN], [1]))).is_err());
        // An empty membrane is legitimate. Do not reject constant finite logits
        // in place of propagating the actual execution failure.
        assert_eq!(read_window(|| Ok(TensorData::new(vec![-1.0f32; 8], [8]))).unwrap(), vec![-1.0; 8]);
    }

    #[test]
    fn save_load_half() {
        let dev = Device::flex();
        let net = MemNet::new(&NetConfig::default(), &dev);
        let dir = std::env::temp_dir();
        let (a, b) = (dir.join("tmv-mem-f32.safetensors"), dir.join("tmv-mem-f16.safetensors"));
        save(&net, &a, false).unwrap();
        save(&net, &b, true).unwrap();
        assert!(!is_half(&a).unwrap() && is_half(&b).unwrap());
        assert!(std::fs::metadata(&b).unwrap().len() * 3 < std::fs::metadata(&a).unwrap().len() * 2);
        let x = Tensor::<5>::random([1, 1, 32, 32, 32], burn::tensor::Distribution::Normal(0.0, 1.0), &dev);
        let (p, q) = (load_own(&a, &dev).unwrap().forward(x.clone()), load_own(&b, &dev).unwrap().forward(x));
        assert!((p - q).abs().max().into_scalar::<f32>() < 0.05);
    }

    #[test]
    fn starts_cover() {
        assert_eq!(starts(100, 160), vec![-30]);
        assert_eq!(starts(160, 160), vec![0]);
        let s = starts(400, 160);
        assert_eq!(*s.last().unwrap(), 240);
        assert!(s.windows(2).all(|w| w[1] - w[0] <= 107));
        assert_eq!(starts(837, 160).len(), 8);
        assert_eq!(starts_official(128, 160), vec![-16]);
        assert_eq!(starts_official(400, 160), vec![0, 80, 160, 240]);
        assert_eq!(starts_official(410, 160), vec![0, 80, 160, 240, 250]);
    }

    #[test]
    fn clean_drops_small() {
        let n = [10, 10, 10];
        let mut m = vec![false; 1000];
        for x in 0..8 {
            for y in 0..8 {
                m[(5 * 10 + y) * 10 + x] = true;
            }
        }
        m[999] = true;
        let (k, c) = clean(&m, n, 10);
        assert_eq!(c, 1);
        assert!(!k[999]);
        assert_eq!(k.iter().filter(|&&b| b).count(), 64);
    }

    #[test]
    fn native_patch_side_matches_reference_rounding() {
        assert_eq!(physical_patch(13.4807968), 120);
        assert_eq!(physical_patch(15.252), 106);
        assert_eq!(physical_patch(10.0), 160);
        assert_eq!(physical_patch(4.5527935), 352);
        assert_eq!(physical_patch(8.0), 200);
        assert_eq!(physical_patch(0.5001), 3200);
        assert_eq!(physical_patch(12.8), 126);
        assert_eq!(physical_patch(32.0), 50);
        assert_eq!(physical_patch(128.0), 12); // exact12.5: NumPy ties-to-even
        assert_eq!(physical_patch(f32::from_bits(10.0f32.to_bits()+1)), 160);
        assert_eq!(physical_patch(f32::MAX), 2);
        for pixel in [10.00001,12.0,15.252,100.0,1000.0,f32::MAX] {
            let side=physical_patch(pixel);
            assert!((2..=WINDOW).contains(&side) && side.is_multiple_of(2));
        }
    }

    #[test]
    fn patch_logits_use_half_pixel_linear_without_antialias() {
        let input: Vec<_>=(0..64).map(|i| (i%4+10*(i/4%4)+100*(i/16)) as f32).collect();
        let out=resample_linear(&input,[4;3],[2;3],false);
        assert_eq!(out,vec![55.5,57.5,75.5,77.5,255.5,257.5,275.5,277.5]);
        let up=resample_linear(&[0.0,1.0,10.0,11.0,100.0,101.0,110.0,111.0],[2;3],[4;3],false);
        assert_eq!(up[0],0.0);
        assert_eq!(up[21],27.75);
        assert_eq!(up[63],111.0);
    }

    #[test]
    fn resample_keeps_constant() {
        let v = vec![3.0f32; 20 * 20 * 20];
        let r = resample(&v, [20; 3], [7, 9, 11]);
        assert!(r.iter().all(|&x| (x - 3.0).abs() < 1e-4));
    }

    thread_local! {
        /// The window (counted from 0 over all copies) at which `score`
        /// is made to fail on this thread.
        pub(super) static FAIL_AT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    }

    /// A GPU failure after a whole mirrored copy leaves that copy's
    /// segmentation as the result; one in the first copy is an error.
    #[test]
    fn a_failure_after_the_first_copy_keeps_what_is_finished() {
        let _one = crate::live::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dev = Device::flex();
        let cfg = NetConfig { widths: vec![2, 4, 4], blocks: vec![1, 1, 1], heads: 1 };
        let net = Model::Own(MemNet::new(&cfg, &dev));
        let n = [WINDOW, WINDOW, 8];
        let v: Vec<f32> = (0..n[0] * n[1] * n[2]).map(|i| ((i % 7) as f32 - 3.0) / 3.0 + ((i / n[0]) % 5) as f32 * 0.2).collect();
        let (whole, stats) = score(&dev, &net, &v, n, Pass::Budget(0.0), &mut |_| {}).unwrap();
        assert_eq!((stats.windows, stats.copies, stats.cut_short.is_some()), (1, 1, false));
        // All eight copies set out for; the second one's window fails.
        FAIL_AT.with(|f| f.set(Some(1)));
        let (part, stats) = score(&dev, &net, &v, n, Pass::Official, &mut |_| {}).unwrap();
        assert_eq!(stats.copies, 1);
        let why = stats.cut_short.expect("said");
        assert!(why.contains("第 2/8 遍") && why.contains("前 1 遍"), "{why}");
        assert_eq!(part, whole);
        FAIL_AT.with(|f| f.set(Some(0)));
        let failed = score(&dev, &net, &v, n, Pass::Official, &mut |_| {});
        FAIL_AT.with(|f| f.set(None));
        assert!(format!("{:#}", failed.err().expect("an error")).contains("结果未保存"));
    }

    /// `score` draws what each window found into the live map (`live`) and
    /// marks the window it is reading.
    #[test]
    fn score_fills_the_live_map() {
        let _one = crate::live::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dev = Device::flex();
        let cfg = NetConfig { widths: vec![2, 4, 4], blocks: vec![1, 1, 1], heads: 1 };
        let net = Model::Own(MemNet::new(&cfg, &dev));
        let n = [WINDOW + 40, WINDOW, 8];
        let v: Vec<f32> = (0..n[0] * n[1] * n[2]).map(|i| ((i % 7) as f32 - 3.0) / 3.0 + ((i / n[0]) % 5) as f32 * 0.2).collect();
        crate::live::start(1, n, n, vec![[0; 4], [255, 196, 0, 255]]);
        let mut boxes = vec![];
        let (logits, stats) = score(&dev, &net, &v, n, Pass::Budget(0.0), &mut |_| {
            boxes.push(crate::live::MAP.lock().unwrap().as_ref().unwrap().busy);
        })
        .unwrap();
        assert_eq!((stats.windows, stats.copies), (2, 1));
        // The windows read, in order, clipped to the volume.
        assert_eq!(boxes, vec![Some([0, 0, 0, WINDOW, WINDOW, 8]), Some([40, 0, 0, WINDOW + 40, WINDOW, 8])]);
        let map = crate::live::MAP.lock().unwrap().take().unwrap();
        assert_eq!(map.busy, None);
        let want: Vec<u8> = logits.iter().map(|&s| u8::from(s > 0.0)).collect();
        assert_eq!(map.cells, want);
    }

    #[test]
    fn net_shapes() {
        let dev = Device::flex();
        let cfg = NetConfig { widths: vec![4, 8, 8], blocks: vec![1, 1, 1], heads: 2 };
        let net = MemNet::new(&cfg, &dev);
        assert_eq!(net.align(), 4);
        let x = Tensor::<5>::zeros([1, 1, 8, 12, 16], &dev);
        let o = net.forward_all(x.clone());
        assert_eq!(o.len(), 2);
        assert_eq!(o[0].dims(), [1, 1, 8, 12, 16]);
        assert_eq!(o[1].dims(), [1, 1, 4, 6, 8]);
        assert_eq!(net.forward(x.clone()).dims(), [1, 1, 8, 12, 16]);
        let l = net::loss(o[0].clone(), Tensor::<5>::zeros([1, 1, 8, 12, 16], &dev));
        assert!(l.into_scalar::<f32>().is_finite());
        let y = Tensor::<5>::ones([1, 1, 8, 12, 16], &dev);
        let s = net::skeleton_loss(o[0].clone(), y);
        assert!(s.into_scalar::<f32>().is_finite());
    }

    #[test]
    fn tmv_segnet_m_fp16_auto_load_and_parity() {
        use crate::autoseg::segnet::{SegNetMConfig, SegNormKind, TmvSegNetM};
        let dev = Device::flex();
        let cfg = SegNetMConfig::compact_with_norm(SegNormKind::Batch, 1);
        let net = TmvSegNetM::new(&cfg, &dev);
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("tmv-seg-m-test.safetensors");
        let mut store = SafetensorsStore::from_file(&p)
            .overwrite(true)
            .with_to_adapter(burn_store::HalfPrecisionAdapter::new());
        net.save_into(&mut store).unwrap();

        let loaded = load(&p, &dev).unwrap();
        assert_eq!(loaded.tag(), "tmvseg-m");
        assert_eq!(loaded.window(), 128);
        assert!(!loaded.xyz());
        let x = Tensor::<5>::random([1, 1, 16, 16, 16], burn::tensor::Distribution::Normal(0.0, 1.0), &dev);
        let y_ref = net.forward(x.clone());
        let y_got = loaded.forward(x);
        let max_diff = (y_ref - y_got).abs().max().into_scalar::<f32>();
        assert!(max_diff.is_finite() && max_diff < 2e-2, "fp16 roundtrip max_diff={max_diff}");
    }

    #[test]
    fn geodesic_sheet_recovery_closes_in_sheet_gap_and_never_bridges_12nm_cleft() {
        // 1.0 nm/px grid (10 Å/px), 48x48x32:
        // Two parallel sheets at y=16 and y=28 (12 nm center-to-center cleft!).
        // Sheet A (y=16) has a 4 nm faint in-sheet hole (x=22..26, logit=-0.50).
        // Cleft corridor (y=19..25) has adversarial weak positive-ish bridge logit=-0.40 AND
        // coarse logit=+0.60 (Astra R2 attack vector!).
        let n = [48, 48, 32];
        let len = n[0] * n[1] * n[2];
        let mut l_fine = vec![-3.0f32; len];
        let mut l_coarse = vec![-3.0f32; len];
        for z in 4..28 {
            for y in 0..n[1] {
                for x in 6..42 {
                    let i = (z * n[1] + y) * n[0] + x;
                    let dy_a = (y as f32 - 16.0).abs();
                    let dy_b = (y as f32 - 28.0).abs();
                    if dy_a <= 1.5 {
                        let base = 2.0 * (-0.5 * (dy_a / 1.2).powi(2)).exp() - 0.3;
                        l_fine[i] = if x >= 22 && x <= 25 { -0.50 } else { base };
                        l_coarse[i] = 1.5;
                    }
                    if dy_b <= 1.5 {
                        l_fine[i] = 2.0 * (-0.5 * (dy_b / 1.2).powi(2)).exp() - 0.3;
                        l_coarse[i] = 1.5;
                    }
                    // Astra R2 attack: 1-vox cleft bridge at x=15, y=18..26 with L_f=-0.7, L_c=+0.6!
                    if x == 15 && y >= 18 && y <= 26 {
                        l_fine[i] = -0.7;
                        l_coarse[i] = 0.6;
                    }
                    // Missed third oblique/isolated sheet at y=40 (L_f=-1.0, L_c=+1.2 ridge!)
                    let dy_c = (y as f32 - 40.0).abs();
                    if dy_c <= 2.5 && x >= 10 && x <= 38 {
                        l_fine[i] = -1.0;
                        l_coarse[i] = 1.2 * (-0.5 * (dy_c / 1.4).powi(2)).exp() - 0.1;
                    }
                }
            }
        }
        // Test 1: Coarse pyramid fusion MUST recover missed sheet at y=40 AND VETO cleft bridge at y=22!
        let (fused, prom) = fuse_coarse_pyramid_ridge(&l_fine, &l_coarse, n, 10.0);
        let idx_bridge = (16 * n[1] + 22) * n[0] + 15;
        assert!(!prom[idx_bridge], "Astra R2 cleft bridge at y=22 MUST be vetoed!");
        assert!(fused[idx_bridge] <= 0.0, "Fused cleft logit MUST stay <= 0!");
        let idx_missed = (16 * n[1] + 40) * n[0] + 24;
        assert!(prom[idx_missed], "Missed sheet crest at y=40 MUST be recovered by coarse pyramid!");

        // Test 2: Geodesic recovery closes in-sheet 4 nm hole at (x=23, y=16) with ZERO cleft crossing!
        let rec = recover_sheet_geodesic(&l_fine, n, 10.0, 0.0, -0.75, 6.0, 1.5);
        let idx_hole = (16 * n[1] + 16) * n[0] + 23;
        assert!(rec[idx_hole], "In-sheet faint gap at y=16 MUST be closed!");
        for z in 4..28 {
            for x in 6..42 {
                assert!(!rec[(z * n[1] + 22) * n[0] + x], "12 nm cleft midline y=22 MUST remain 100% empty!");
            }
        }
        // Test 3: Finite-safe exact_stats ignores NaN/Inf cleanly
        let (m, s) = exact_stats(&[1.0, 3.0, f32::NAN, f32::INFINITY]);
        assert!((m - 2.0).abs() < 1e-5 && (s - 1.0).abs() < 1e-5);
    }

    #[test]
    fn multiscale_membrane_fusion_preserves_peer_l2_blocks_cleft_and_rejects_flat_contamination() {
        // 48 x 48 x 40 grid @ 10 Å/px (1.0 nm/vox):
        // - Two parallel vertical sheets at y=16 & y=28 (12 nm cleft at y=22), both positive in L1 & L2.
        // - A bin2-only crisp vertical wall at y=8 (L2=+2.2, noisy L1=-0.8) -> MUST survive as MEM_PROV_BIN2_VERIFIED!
        // - A blurry bridge at y=22 in L2/L4 where L1=-1.2 sees the cleft -> MUST be cleft-vetoed!
        // - A huge flat horizontal contamination slab at z=35 in L4 (touching wall y=16) -> MUST be rejected by CoarseOnly area/rim gate!
        let n = [48, 48, 40];
        let total = n[0] * n[1] * n[2];
        let mut l1 = vec![-2.0f32; total];
        let mut l2 = vec![-2.0f32; total];
        let mut l4 = vec![-2.0f32; total];
        for z in 4..36 {
            for y in 2..46 {
                for x in 4..44 {
                    let i = (z * n[1] + y) * n[0] + x;
                    // Parallel walls at y=16 and y=28
                    if (y as isize - 16).abs() <= 1 || (y as isize - 28).abs() <= 1 {
                        l1[i] = 2.2;
                        l2[i] = 2.4;
                        l4[i] = 2.0;
                    }
                    // Crisp bin2 wall at y=8 where noisy bin1 dropped to -0.8
                    if (y as isize - 8).abs() <= 1 && x >= 10 && x <= 38 && z >= 8 && z <= 32 {
                        l1[i] = -0.8;
                        l2[i] = 2.3;
                        l4[i] = 1.8;
                    }
                    // Blurry L2/L4 bridge inside 12 nm cleft at y=22 (x=20..24) where L1 sees clean cleft (-1.2)
                    if x >= 20 && x <= 24 && y >= 18 && y <= 26 && z >= 12 && z <= 28 {
                        l1[i] = -1.2;
                        l2[i] = 1.1;
                        l4[i] = 1.5;
                    }
                    // Huge flat horizontal surface contamination slab at z=34 in L4 ONLY (touches y=16!)
                    if (z as isize - 34).abs() <= 1 {
                        let dz = (z as f32 - 34.0).abs();
                        l4[i] = l4[i].max(2.0 * (-0.5 * dz * dz).exp());
                    }
                }
            }
        }
        let res = fuse_multiscale_membrane_logits(Some(&l1), Some(&l2), Some(&l4), n, 10.0);

        // 1. Peer bin2 wall at (x=24, y=8, z=20) MUST survive noisy bin1 with prov == MEM_PROV_BIN2_VERIFIED!
        let idx_b2 = (20 * n[1] + 8) * n[0] + 24;
        assert!(res.mask_w[idx_b2], "CR-1: crisp bin2 wall must survive noisy bin1!");
        assert_eq!(res.prov_w[idx_b2], MEM_PROV_BIN2_VERIFIED);

        // 2. 12 nm cleft midline at (x=22, y=22, z=20) MUST be cleft-vetoed!
        let idx_cleft = (20 * n[1] + 22) * n[0] + 22;
        assert!(!res.mask_w[idx_cleft], "CR-1: L1 cleft must veto L2/L4 bridge at y=22!");

        // 3. Distant flat contamination slab at (x=38, y=40, z=34) MUST be rejected by CoarseOnly cap rules!
        let idx_contam = (34 * n[1] + 40) * n[0] + 38;
        assert!(!res.mask_w[idx_contam], "CR-10: huge horizontal surface contamination must NOT flood as CoarseOnly!");
    }
}
