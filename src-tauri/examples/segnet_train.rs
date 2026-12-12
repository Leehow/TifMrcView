//! Trainer for TifMrcView Pro's Apache-2.0 Custom-Op `TmvSegNetM` (5.44M params, 10.4 MB fp16).
//!
//! Built directly on our custom fused 3D U-Net operators (`conv_grad`: `conv3d_act`,
//! `raise3d_act`, `conv3d_cat_act`, `batch_norm3d_act`, `to_amp`/`from_amp`, `LossScaler`,
//! `adamw`), targeting native BF16 Tensor Cores on NVIDIA L4 / RTX 5080 / A100.
//!
//! Trained on permissive CC-BY-4.0 / CC0 NIfTI patches (`imagesTr/X_0000.nii.gz`,
//! `labelsTr/X.nii.gz` with exact `{0=bg, 1=membrane, 2=ignore}`).
//! Supports:
//! - Explicit specimen-group validation lock (`--val-names ...`) so adding external datasets
//!   never contaminates or shifts the held-out Zenodo 15089686 validation split.
//! - Stratified extra-dataset mixing (`--extra-data <dir> --extra-prob 0.30`) sampling
//!   uniformly by specimen group (handling partial-annotation narrow-band `IGNORE=2` masks).
//! - v2 acquisition-aware augmentation (`--v2`: 3D Fourier missing-wedge + spectrally shaped
//!   heavy WBP noise + 75% Z-axis preservation + 7–16 Å physical zoom + soft label threshold).
//! - Recall-balanced Masked Tversky + BCE loss (`--tversky-fn 0.65`) + interior-guarded skeleton loss.
//! - Dual-domain validation on ALL held-out val crops (clean + deterministic synthetic WBP+wedge).
//! - Clean BN running-stats recalibration pass (`--recal-bn 300`) before final/best export.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::mpsc::sync_channel;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use burn::module::Module;
use burn::optim::GradientsParams;
use burn::tensor::{DType, Device, Tensor, TensorData};
use burn_store::{ModuleSnapshot, SafetensorsStore};
use rayon::prelude::*;
use tifmrcview_lib::autoseg::eval::evaluate_volumes;
use tifmrcview_lib::autoseg::segnet::{SegNetMConfig, SegNormKind, TmvSegNetM};
use tifmrcview_lib::conv_grad::{self, LossScaler};
use tifmrcview_lib::membrane::{self, augment, nifti};

struct Args {
    data: PathBuf,
    extra_data: Option<PathBuf>,
    extra_prob: f32,
    out: PathBuf,
    steps: usize,
    start: usize,
    batch: usize,
    patch: usize,
    lr: f64,
    val_groups: usize,
    val_names: Vec<String>,
    val_every: usize,
    resume: Option<PathBuf>,
    bench: usize,
    backend: String,
    workers: usize,
    skel: f32,
    skel_level: usize,
    norm: SegNormKind,
    weight_decay: f32,
    save_dir: Option<PathBuf>,
    v2_aug: bool,
    tversky_fn: f32,
    seed: u64,
    recal_bn: usize,
    wbp_val_weight: f64,
}

fn parse_norm(s: &str) -> Result<SegNormKind> {
    match s.to_ascii_lowercase().as_str() {
        "batch" | "bn" => Ok(SegNormKind::Batch),
        "instance" | "in" => Ok(SegNormKind::Instance),
        "none" => Ok(SegNormKind::None),
        other => bail!("unknown --norm `{other}` (use batch|instance|none)"),
    }
}

fn args() -> Result<Args> {
    let mut a = Args {
        data: PathBuf::new(),
        extra_data: None,
        extra_prob: 0.30,
        out: PathBuf::from("tmv_seg_m.safetensors"),
        steps: 25_000,
        start: 0,
        batch: 2,
        patch: 128,
        lr: 1e-3,
        val_groups: 4,
        val_names: vec![],
        val_every: 1000,
        resume: None,
        bench: 0,
        backend: "auto".into(),
        workers: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).clamp(2, 12),
        skel: 0.5,
        skel_level: 1,
        norm: SegNormKind::Batch,
        weight_decay: 1e-4,
        save_dir: None,
        v2_aug: false,
        tversky_fn: 0.5,
        seed: 20261210,
        recal_bn: 0,
        wbp_val_weight: 0.0,
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        let key = v[i].as_str();
        if key == "--v2" {
            a.v2_aug = true;
            if (a.tversky_fn - 0.5).abs() < 1e-6 {
                a.tversky_fn = 0.65;
            }
            if a.recal_bn == 0 {
                a.recal_bn = 250;
            }
            if a.wbp_val_weight == 0.0 {
                a.wbp_val_weight = 0.45;
            }
            i += 1;
            continue;
        }
        let val = v.get(i + 1).cloned().unwrap_or_default();
        match key {
            "--data" => a.data = val.into(),
            "--extra-data" => a.extra_data = Some(val.into()),
            "--extra-prob" => a.extra_prob = val.parse()?,
            "--out" => a.out = val.into(),
            "--steps" => a.steps = val.parse()?,
            "--start-step" => a.start = val.parse()?,
            "--batch" => a.batch = val.parse()?,
            "--patch" => a.patch = val.parse()?,
            "--lr" => a.lr = val.parse()?,
            "--val-groups" | "--val" => a.val_groups = val.parse()?,
            "--val-names" => {
                a.val_names = val
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
            "--val-every" => a.val_every = val.parse()?,
            "--resume" => a.resume = Some(val.into()),
            "--bench" => a.bench = val.parse()?,
            "--backend" => a.backend = val,
            "--workers" => a.workers = val.parse()?,
            "--skel" => a.skel = val.parse()?,
            "--skel-level" => a.skel_level = val.parse()?,
            "--norm" => a.norm = parse_norm(&val)?,
            "--wd" => a.weight_decay = val.parse()?,
            "--backup-dir" => a.save_dir = Some(val.into()),
            "--tversky-fn" => a.tversky_fn = val.parse()?,
            "--seed" => a.seed = val.parse()?,
            "--recal-bn" => a.recal_bn = val.parse()?,
            "--wbp-val-weight" => a.wbp_val_weight = val.parse()?,
            o => bail!("unknown argument {o}"),
        }
        i += 2;
    }
    Ok(a)
}

fn device(name: &str) -> Device {
    match name {
        #[cfg(feature = "train-tch")]
        #[allow(deprecated)]
        "tch" => Device::libtorch_cuda(0),
        #[cfg(feature = "train-cuda")]
        "cuda" => Device::cuda(0),
        #[cfg(feature = "train-vulkan")]
        "vulkan" => Device::vulkan(burn::tensor::DeviceKind::DiscreteGpu(0)),
        "cpu" => Device::flex(),
        _ => {
            #[cfg(feature = "train-cuda")]
            return Device::cuda(0);
            #[cfg(all(feature = "train-tch", not(feature = "train-cuda")))]
            #[allow(deprecated)]
            return Device::libtorch_cuda(0);
            #[allow(unreachable_code)]
            tifmrcview_lib::classify::device().0
        }
    }
}

/// Specimen-level grouping key from filename so patches extracted from the same
/// tomogram never split across train and validation sets!
fn specimen_group(path: &Path) -> String {
    let stem = path.file_name().unwrap_or_default().to_string_lossy();
    let s = stem
        .strip_suffix(".nii.gz")
        .or_else(|| stem.strip_suffix(".nii"))
        .unwrap_or(&stem);
    let s = s.strip_suffix("_0000").unwrap_or(s);
    if let Some((prefix, _)) = s.rsplit_once("_patch") {
        return prefix.to_string();
    }
    if let Some((prefix, suffix)) = s.rsplit_once('_') {
        if suffix.chars().all(|c| c.is_ascii_digit()) && !prefix.is_empty() {
            return prefix.to_string();
        }
    }
    s.to_string()
}

fn pairs(dir: &Path) -> Result<Vec<(PathBuf, PathBuf)>> {
    let mut out = vec![];
    let mut missing = 0usize;
    for e in std::fs::read_dir(dir.join("imagesTr"))
        .with_context(|| format!("missing imagesTr under {}", dir.display()))?
    {
        let p = e?.path();
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        if !name.ends_with(".nii.gz") && !name.ends_with(".nii") {
            continue;
        }
        let lab = name.replacen("_0000.nii", ".nii", 1);
        let lp = dir.join("labelsTr").join(&lab);
        if lp.exists() {
            out.push((p, lp));
        } else {
            missing += 1;
        }
    }
    if missing > 0 {
        bail!("{} image files under {} lack matching labelsTr files", missing, dir.display());
    }
    out.sort();
    Ok(out)
}

struct Patch {
    n: [usize; 3],
    img: Vec<f32>,
    lab: Vec<u8>,
    dense_ratio: f32,
}

fn read_patch(p: &(PathBuf, PathBuf)) -> Result<Patch> {
    let i = nifti::read(&p.0).with_context(|| format!("read image {}", p.0.display()))?;
    let l = nifti::read(&p.1).with_context(|| format!("read label {}", p.1.display()))?;
    if i.n != l.n {
        bail!("{}: image {:?} vs labels {:?}", p.0.display(), i.n, l.n);
    }
    // Strict label validation: reject unexpected values (e.g. 255 or multi-class IDs > 2)
    let mut lab = Vec::with_capacity(l.v.len());
    let mut known = 0usize;
    for &raw in &l.v {
        let r = raw.round();
        if !raw.is_finite() || (raw - r).abs() > 0.05 || !(0.0..=2.0).contains(&r) {
            bail!(
                "{}: invalid label value {} (expected strictly 0=BG, 1=MEM, 2=IGNORE)",
                p.1.display(),
                raw
            );
        }
        let v = r as u8;
        if v < 2 {
            known += 1;
        }
        lab.push(v);
    }
    let n = i.v.len() as f64;
    let m = i.v.iter().map(|&x| x as f64).sum::<f64>() / n;
    let s = (i.v.iter().map(|&x| (x as f64 - m).powi(2)).sum::<f64>() / n)
        .sqrt()
        .max(1e-6);
    Ok(Patch {
        n: i.n,
        img: i.v.iter().map(|&x| ((x as f64 - m) / s) as f32).collect(),
        lab,
        dense_ratio: known as f32 / l.v.len().max(1) as f32,
    })
}

fn upload_labels(l: &[u8], b: usize, s: usize, dev: &Device) -> Tensor<5> {
    Tensor::from_data(TensorData::new(l.iter().map(|&v| v as f32).collect::<Vec<f32>>(), [b, 1, s, s, s]), dev)
}

fn save_segnet(net: &TmvSegNetM, path: &Path, half: bool) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let tmp = path.with_extension("tmp.safetensors");
    let mut store = SafetensorsStore::from_file(&tmp);
    if half {
        store = store.with_to_adapter(burn_store::HalfPrecisionAdapter::new());
    }
    net.save_into(&mut store).map_err(|e| anyhow::anyhow!("save {}: {e:?}", path.display()))?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn load_segnet(cfg: &SegNetMConfig, path: &Path, dev: &Device) -> Result<TmvSegNetM> {
    let mut net = TmvSegNetM::new(cfg, dev);
    let mut store = SafetensorsStore::from_file(path);
    let r = net.load_from(&mut store).map_err(|e| anyhow::anyhow!("load {}: {e:?}", path.display()))?;
    if !r.missing.is_empty() {
        bail!("checkpoint {} missing {} params", path.display(), r.missing.len());
    }
    Ok(net)
}

fn mirror_backup(src: &Path, backup_dir: &Option<PathBuf>) {
    if let Some(dir) = backup_dir {
        let _ = std::fs::create_dir_all(dir);
        if let Some(name) = src.file_name() {
            let _ = std::fs::copy(src, dir.join(name));
        }
    }
}

/// Evaluates `valid` on a set of `(crop, label)` pairs and returns `(mean_dice, mean_sd2, mean_cldice)`.
fn eval_crops(valid: &TmvSegNetM, crops: &[(Vec<f32>, Vec<u8>)], p: usize, dev: &Device) -> (f64, f64, f64) {
    let (mut sum_dice, mut sum_sd2, mut sum_cl, mut n_ok) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    for (vx, vl) in crops {
        let xt = Tensor::<5>::from_data(TensorData::new(vx.clone(), [1, 1, p, p, p]), dev);
        let logits: Vec<f32> = valid.forward(xt).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let pred_u16: Vec<u16> = logits
            .iter()
            .zip(vl)
            .map(|(&s, &l)| if l == augment::IGNORE { 0 } else if s > 0.0 { 1 } else { 0 })
            .collect();
        let gt_u16: Vec<u16> = vl.iter().map(|&l| if l == augment::MEM { 1 } else { 0 }).collect();
        if let Ok(rep) = evaluate_volumes(&pred_u16, &gt_u16, [p, p, p], [10.0; 3], "val", "gt") {
            if let Some(c) = rep.classes.first() {
                sum_dice += c.dice;
                sum_sd2 += c.surface_dice_2nm;
                sum_cl += c.cl_dice;
                n_ok += 1;
            }
        }
    }
    let denom = n_ok.max(1) as f64;
    (sum_dice / denom, sum_sd2 / denom, sum_cl / denom)
}

/// Runs a short forward-only BN recalibration sweep on lightly augmented training patches
/// (in autodiff train mode, zero parameter updates) so BN running_mean / running_var reflect
/// a clean, low-variance estimate of the training distribution before checkpoint export.
fn recalibrate_bn(net: &TmvSegNetM, train_groups: &[Vec<Patch>], p: usize, batch: usize, passes: usize, seed: u64, ad: &Device) {
    if passes == 0 || train_groups.is_empty() {
        return;
    }
    let mut rng = augment::Rng(seed ^ 0x517C_C1B7_2722_0A95);
    let mut cfg = augment::AugmentV2Config::default();
    cfg.wedge_prob = 0.25;
    cfg.wbp_noise_prob = 0.25;
    cfg.wbp_noise_sd_range = [0.2, 1.5];
    cfg.zoom_prob = 0.35;
    let n_steps = (passes / batch.max(1)).max(1);
    for _ in 0..n_steps {
        let mut bx = Vec::with_capacity(batch * p * p * p);
        for _ in 0..batch {
            let g = &train_groups[rng.below(train_groups.len())];
            let pt = &g[rng.below(g.len())];
            let (xi, _) = augment::sample_v2(&pt.img, &pt.lab, pt.n, p, &mut rng, &cfg);
            bx.extend(xi);
        }
        let x = Tensor::<5>::from_data(TensorData::new(bx, [batch, 1, p, p, p]), ad);
        // Consume & free Burn's Autodiff tape via backward() without stepping the optimizer;
        // forward()-only leaks activations on the tape and OOMs over repeated passes!
        let y = net.forward(x);
        let _ = y.mean().backward();
        let _ = ad.sync();
    }
}

fn load_grouped_patches(pairs_list: &[(PathBuf, PathBuf)]) -> Result<Vec<Vec<Patch>>> {
    let mut by_g: BTreeMap<String, Vec<(PathBuf, PathBuf)>> = BTreeMap::new();
    for pair in pairs_list {
        by_g.entry(specimen_group(&pair.0)).or_default().push(pair.clone());
    }
    let flat_groups: Vec<Vec<(PathBuf, PathBuf)>> = by_g.into_values().collect();
    flat_groups
        .into_par_iter()
        .map(|list| list.iter().map(read_patch).collect::<Result<Vec<_>>>())
        .collect()
}

fn main() -> Result<()> {
    let v: Vec<String> = std::env::args().collect();
    if v.get(1).map(String::as_str) == Some("--export") && v.len() >= 4 {
        let norm = v.get(5).map(|s| parse_norm(s)).transpose()?.unwrap_or(SegNormKind::Batch);
        let cfg = SegNetMConfig::compact_with_norm(norm, 1);
        let dev = Device::flex();
        let net = load_segnet(&cfg, Path::new(&v[2]), &dev)?;
        save_segnet(&net, Path::new(&v[3]), true)?;
        let back = load_segnet(&cfg, Path::new(&v[3]), &dev)?;
        let x = Tensor::<5>::random([1, 1, 32, 32, 32], burn::tensor::Distribution::Normal(0.0, 1.0), &dev);
        let d = (net.forward(x.clone()) - back.forward(x)).abs().max().into_scalar::<f32>();
        eprintln!("exported fp16 {} (max logit diff {d:.5})", v[3]);
        return Ok(());
    }

    let a = args()?;
    let dev = device(&a.backend);
    let cfg = SegNetMConfig::compact_with_norm(a.norm, 1);
    let ad = dev.clone().autodiff();
    let amp_dt: Option<DType> = conv_grad::amp_dtype_on(&dev);
    let alpha_fp = 1.0 - a.tversky_fn;
    let beta_fn = a.tversky_fn;
    eprintln!(
        "segnet_train | device={dev:?} | amp={amp_dt:?} | norm={:?} | v2_aug={} | tversky(fp={:.2},fn={:.2}) | widths={:?} | patch={}^3 | batch={} | steps={} | lr={} | seed={}",
        a.norm, a.v2_aug, alpha_fp, beta_fn, cfg.widths, a.patch, a.batch, a.steps, a.lr, a.seed
    );

    let all = pairs(&a.data)?;
    if all.is_empty() {
        bail!("no training pairs found in {}", a.data.display());
    }

    // Group primary dataset by specimen prefix so no tomogram leaks between train and val
    let mut groups: BTreeMap<String, Vec<(PathBuf, PathBuf)>> = BTreeMap::new();
    for pair in all {
        groups.entry(specimen_group(&pair.0)).or_default().push(pair);
    }
    let group_keys: Vec<String> = groups.keys().cloned().collect();
    let mut val_set: HashSet<String> = HashSet::new();
    if !a.val_names.is_empty() {
        for vn in &a.val_names {
            if !groups.contains_key(vn) {
                bail!("--val-names specifies unknown specimen group `{vn}`");
            }
            val_set.insert(vn.clone());
        }
    } else {
        let n_val_g = a.val_groups.min(group_keys.len().saturating_sub(1));
        if n_val_g > 0 {
            let stride = (group_keys.len() / n_val_g).max(1);
            for k in 0..n_val_g {
                val_set.insert(group_keys[(k * stride).min(group_keys.len() - 1)].clone());
            }
        }
    }
    let mut train_pairs = Vec::new();
    let mut val_pairs = Vec::new();
    for (g, list) in groups {
        if val_set.contains(&g) {
            val_pairs.extend(list);
        } else {
            train_pairs.extend(list);
        }
    }
    eprintln!(
        "specimen split: {} total groups -> {} train patches ({} groups), {} val patches ({} groups: {:?})",
        group_keys.len(),
        train_pairs.len(),
        group_keys.len() - val_set.len(),
        val_pairs.len(),
        val_set.len(),
        val_set
    );

    let t_load = Instant::now();
    let train_groups: Arc<Vec<Vec<Patch>>> = Arc::new(load_grouped_patches(&train_pairs)?);
    let val_loaded: Vec<Patch> = val_pairs
        .par_iter()
        .map(read_patch)
        .collect::<Result<Vec<_>>>()?;

    // Optional stratified extra dataset (e.g., CZI CryoET Data Portal partial-annotation crops)
    let extra_groups: Arc<Vec<Vec<Patch>>> = if let Some(ed) = &a.extra_data {
        let ep = pairs(ed)?;
        if ep.is_empty() {
            bail!("--extra-data {} contains zero training pairs", ed.display());
        }
        // Leak check: ensure no extra specimen group collides with locked validation groups
        for (img_p, _) in &ep {
            let g = specimen_group(img_p);
            if val_set.contains(&g) {
                bail!("LEAK DETECTED: extra dataset specimen `{g}` is in val_set!");
            }
        }
        let eg = load_grouped_patches(&ep)?;
        let total_ep: usize = eg.iter().map(Vec::len).sum();
        eprintln!(
            "preloaded extra-data: {} patches across {} specimen groups (sampling prob={:.2})",
            total_ep,
            eg.len(),
            a.extra_prob
        );
        Arc::new(eg)
    } else {
        Arc::new(vec![])
    };
    let n_train_patches: usize = train_groups.iter().map(Vec::len).sum();
    eprintln!(
        "preloaded {} primary train patches ({} groups) + {} val patches in {:.1} s",
        n_train_patches,
        train_groups.len(),
        val_loaded.len(),
        t_load.elapsed().as_secs_f64()
    );
    if train_groups.is_empty() {
        bail!("failed to load any training patches");
    }

    let p = a.patch;
    let heads = cfg.heads;
    let v2_aug = a.v2_aug;
    let extra_prob = if extra_groups.is_empty() { 0.0 } else { a.extra_prob.clamp(0.0, 0.9) };
    let (tx, rx) = sync_channel::<(Vec<f32>, Vec<Vec<u8>>, bool)>(4 * a.batch + 8);
    for w in 0..a.workers {
        let tx = tx.clone();
        let tr = train_groups.clone();
        let ex = extra_groups.clone();
        let worker_seed = a.seed ^ 0x9E37_79B9_7F4A_7C15 ^ ((w as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        std::thread::spawn(move || {
            let mut rng = augment::Rng(worker_seed);
            let aug_cfg = augment::AugmentV2Config::default();
            loop {
                let use_extra = !ex.is_empty() && rng.chance(extra_prob);
                let pool = if use_extra { &ex } else { &tr };
                // Stratified by specimen group first, then uniform patch within specimen
                let grp = &pool[rng.below(pool.len())];
                let patch = &grp[rng.below(grp.len())];
                let (x, l) = if v2_aug {
                    augment::sample_v2(&patch.img, &patch.lab, patch.n, p, &mut rng, &aug_cfg)
                } else {
                    augment::sample(&patch.img, &patch.lab, patch.n, p, &mut rng)
                };
                let dense_ok = patch.dense_ratio >= 0.60;
                let mut ys = vec![l];
                for h in 1..heads {
                    ys.push(augment::halve(&ys[h - 1], p >> (h - 1)));
                }
                if tx.send((x, ys, dense_ok)).is_err() {
                    return;
                }
            }
        });
    }
    drop(tx);

    // Prepare ALL held-out validation center crops (clean + deterministic synthetic WBP+wedge!)
    let val_crops: Vec<(Vec<f32>, Vec<u8>)> = val_loaded
        .iter()
        .map(|pt| {
            let o: [isize; 3] = std::array::from_fn(|i| (pt.n[i] as isize - p as isize) / 2);
            let vol = tifmrcview_lib::wedge::Vol { n: pt.n, v: tifmrcview_lib::bigbuf::Buf::Mem(pt.img.clone()) };
            let x = vol.cube(o, [p; 3]);
            let lv = tifmrcview_lib::wedge::Vol {
                n: pt.n,
                v: tifmrcview_lib::bigbuf::Buf::Mem(pt.lab.iter().map(|&v| v as f32).collect()),
            };
            let mut l: Vec<u8> = lv.cube(o, [p; 3]).iter().map(|&v| v as u8).collect();
            for z in 0..p {
                for y in 0..p {
                    for xx in 0..p {
                        let c = [xx as isize + o[0], y as isize + o[1], z as isize + o[2]];
                        if (0..3).any(|i| c[i] < 0 || c[i] >= pt.n[i] as isize) {
                            l[(z * p + y) * p + xx] = augment::IGNORE;
                        }
                    }
                }
            }
            (x, l)
        })
        .collect();

    // Deterministic synthetic raw-WBP + missing-wedge validation mirror (measures low-SNR & wedge robustness!)
    let val_crops_wbp: Vec<(Vec<f32>, Vec<u8>)> = if a.wbp_val_weight > 0.0 {
        let mut vrng = augment::Rng(0x5EED_CAFE_BABE_0042);
        val_crops
            .iter()
            .enumerate()
            .map(|(idx, (vx, vl))| {
                let mut x = vx.clone();
                let wedge_deg = if idx % 2 == 0 { 52.0 } else { 58.0 };
                let noise_sd = if idx % 3 == 0 { 2.2 } else { 1.4 };
                augment::apply_acquisition_degradation(&mut x, p, Some(wedge_deg), noise_sd, idx % 2 == 1, &mut vrng);
                // Re-standardize the degraded val crop to match inference normalization
                let n = x.len() as f64;
                let m = x.iter().map(|&v| v as f64).sum::<f64>() / n;
                let sd = (x.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / n).sqrt().max(1e-6);
                let (m, sd) = (m as f32, sd as f32);
                for v in &mut x {
                    *v = (*v - m) / sd;
                }
                (x, vl.clone())
            })
            .collect()
    } else {
        vec![]
    };
    eprintln!(
        "prepared {} clean val crops + {} synthetic WBP+wedge val crops (wbp_val_weight={:.2})",
        val_crops.len(),
        val_crops_wbp.len(),
        a.wbp_val_weight
    );

    let mut net = match &a.resume {
        Some(r) => {
            let n = load_segnet(&cfg, r, &ad)?;
            eprintln!("resumed from {}", r.display());
            n
        }
        None => TmvSegNetM::new(&cfg, &ad),
    };
    eprintln!(
        "TmvSegNetM params = {:.2}M ({:.1} MB fp16)",
        net.num_params() as f64 / 1e6,
        net.num_params() as f64 * 2.0 / 1048576.0
    );

    let mut opt = conv_grad::adamw(a.weight_decay);
    let mut scaler = LossScaler::new();
    let weights = [1.0f32, 0.5, 0.25, 0.125];
    let wsum: f32 = weights[..heads].iter().sum();
    let total = if a.bench > 0 { a.start + a.bench } else { a.steps };

    let (mut avg_loss, mut t_data, mut t_step) = (0.0f32, 0.0f64, 0.0f64);
    let mut best_score = 0.0f64;
    let t0 = Instant::now();

    for step in a.start..total {
        let td = Instant::now();
        let mut bx = Vec::with_capacity(a.batch * p * p * p);
        let mut by: Vec<Vec<u8>> = vec![vec![]; heads];
        let mut all_dense = true;
        for _ in 0..a.batch {
            let (xi, yi, dense_ok) = rx.recv().expect("augment workers stopped");
            all_dense &= dense_ok;
            bx.extend(xi);
            for (h, l) in yi.into_iter().enumerate() {
                by[h].extend(l);
            }
        }
        t_data += td.elapsed().as_secs_f64();

        let ts = Instant::now();
        let x = Tensor::<5>::from_data(TensorData::new(bx, [a.batch, 1, p, p, p]), &ad);
        let outs = net.forward_all(x);
        let mut loss_opt: Option<Tensor<1>> = None;
        for (h, o) in outs.into_iter().enumerate() {
            let s = p >> h;
            let y = upload_labels(&by[h], a.batch, s, &ad);
            let mut l = membrane::net::loss_tversky(o.clone(), y.clone(), alpha_fp, beta_fn);
            // Apply interior-guarded skeleton loss only on fully-annotated dense batches
            if all_dense && h == a.skel_level && a.skel > 0.0 {
                l = (l + membrane::net::skeleton_loss(o, y) * a.skel) / (1.0 + a.skel);
            }
            let l = l * (weights[h] / wsum);
            loss_opt = Some(match loss_opt {
                Some(acc) => acc + l,
                None => l,
            });
        }
        let loss = loss_opt.unwrap();
        let lv: f32 = loss.clone().into_data().convert::<f32>().try_into_vec::<f32>().unwrap()[0];
        if !lv.is_finite() {
            bail!("non-finite loss at step {}: {}", step + 1, lv);
        }
        avg_loss = if step == a.start { lv } else { avg_loss + 0.02 * (lv - avg_loss) };

        let grads = scaler.scale(loss).backward();
        let gp = GradientsParams::from_grads(grads, &net);
        let rel = (step - a.start) as f64;
        let span = (total - a.start).max(1) as f64;
        let progress = (rel / span).clamp(0.0, 1.0);
        let lr = if rel < 200.0 {
            a.lr * ((rel + 1.0) / 200.0)
        } else {
            let cos = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
            1e-5 + (a.lr - 1e-5) * cos
        };
        net = scaler.step(&mut opt, lr, net, gp);
        let _ = ad.sync();
        t_step += ts.elapsed().as_secs_f64();

        let k = step + 1 - a.start;
        if k % 50 == 0 || a.bench > 0 {
            eprintln!(
                "step {:5}/{} | loss {:.4} (ema {:.4}) | lr {:.6} | {:.3} s/step (data {:.3}s) | skipped {} | {:.1} min",
                step + 1,
                total,
                lv,
                avg_loss,
                lr,
                t_step / k as f64,
                t_data / k as f64,
                scaler.skipped_steps(),
                t0.elapsed().as_secs_f64() / 60.0
            );
        }

        let last = step + 1 == total;
        if a.bench == 0 && !val_crops.is_empty() && ((step + 1) % a.val_every == 0 || last) {
            if a.recal_bn > 0 && a.norm == SegNormKind::Batch {
                // Full BN sweep at final step, fast 64-patch sweep at intermediate vals to eliminate
                // running-stat jitter from heavy WBP noise training batches!
                let n_recal = if last { a.recal_bn } else { a.recal_bn.min(64) };
                eprintln!("recalibrating BN running stats over {} patches...", n_recal);
                recalibrate_bn(&net, &train_groups, p, a.batch, n_recal, a.seed + step as u64, &ad);
            }
            let valid = net.valid();
            let (d, sd2, cl) = eval_crops(&valid, &val_crops, p, &dev);
            let (wd, wsd2, wcl) = if !val_crops_wbp.is_empty() {
                eval_crops(&valid, &val_crops_wbp, p, &dev)
            } else {
                (d, sd2, cl)
            };
            let w_w = a.wbp_val_weight.clamp(0.0, 0.8);
            let score = (1.0 - w_w) * sd2 + w_w * wsd2;
            eprintln!(
                ">>> VAL step {}: Clean(Dice={:.4} SD@2nm={:.4} cl={:.4}) | WBP(Dice={:.4} SD@2nm={:.4} cl={:.4}) | score={:.4} (best={:.4})",
                step + 1,
                d,
                sd2,
                cl,
                wd,
                wsd2,
                wcl,
                score,
                best_score.max(score)
            );
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(a.out.with_extension("metrics.jsonl"))
            {
                use std::io::Write;
                let _ = writeln!(
                    f,
                    "{{\"step\":{},\"ema_loss\":{:.5},\"lr\":{:.7},\"dice\":{:.5},\"surface_dice_2nm\":{:.5},\"cl_dice\":{:.5},\"wbp_dice\":{:.5},\"wbp_sd2\":{:.5},\"wbp_cl\":{:.5},\"score\":{:.5},\"minutes\":{:.2}}}",
                    step + 1,
                    avg_loss,
                    lr,
                    d,
                    sd2,
                    cl,
                    wd,
                    wsd2,
                    wcl,
                    score,
                    t0.elapsed().as_secs_f64() / 60.0
                );
            }
            save_segnet(&valid, &a.out, false)?;
            let step_file = a.out.with_extension("step");
            std::fs::write(&step_file, format!("{}\n", step + 1))?;
            mirror_backup(&a.out, &a.save_dir);
            mirror_backup(&step_file, &a.save_dir);
            if score > best_score {
                best_score = score;
                let best_f32 = a.out.with_extension("best.safetensors");
                let best_f16 = a.out.with_extension("best_fp16.safetensors");
                save_segnet(&valid, &best_f32, false)?;
                save_segnet(&valid, &best_f16, true)?;
                mirror_backup(&best_f32, &a.save_dir);
                mirror_backup(&best_f16, &a.save_dir);
            }
        } else if a.bench == 0 && (step + 1) % 250 == 0 {
            save_segnet(&net.valid(), &a.out, false)?;
            std::fs::write(a.out.with_extension("step"), format!("{}\n", step + 1))?;
        }
    }
    Ok(())
}
