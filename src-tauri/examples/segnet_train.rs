//! P1 Trainer for TifMrcView Pro's Apache-2.0 Custom-Op `TmvSegNetM` (5.44M params, 10.4 MB fp16).
//!
//! Built directly on our custom fused 3D U-Net operators (`conv_grad`: `conv3d_act`,
//! `raise3d_act`, `conv3d_cat_act`, `batch_norm3d_act`, `to_amp`/`from_amp`, `LossScaler`,
//! `adamw`), targeting native BF16 Tensor Cores on NVIDIA L4 / RTX 5080 / A100.
//!
//! Trained on permissive CC-BY-4.0 / CC0 NIfTI patches (`imagesTr/X_0000.nii.gz`,
//! `labelsTr/X.nii.gz` with 0=bg, 1=membrane, 2=ignore, e.g. Zenodo 15089686).
//! Enforces specimen-prefix grouping when splitting train/val to prevent same-tomogram leakage.
//!
//! Usage (Colab L4 CUDA):
//!   cargo run --release --no-default-features --features pro,train-cuda --example segnet_train -- \
//!       --data /content/zenodo_15089686 --out /content/tmv_seg_m.safetensors \
//!       --steps 25000 --batch 2 --patch 128 --lr 1e-3 --norm batch --val-groups 4
//!
//! Export fp16 deploy weights:
//!   segnet_train --export IN.safetensors OUT_fp16.safetensors [--norm batch|instance]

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
    out: PathBuf,
    steps: usize,
    start: usize,
    batch: usize,
    patch: usize,
    lr: f64,
    val_groups: usize,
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
        out: PathBuf::from("tmv_seg_m.safetensors"),
        steps: 25_000,
        start: 0,
        batch: 2,
        patch: 128,
        lr: 1e-3,
        val_groups: 4,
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
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        let val = v.get(i + 1).cloned().unwrap_or_default();
        match v[i].as_str() {
            "--data" => a.data = val.into(),
            "--out" => a.out = val.into(),
            "--steps" => a.steps = val.parse()?,
            "--start-step" => a.start = val.parse()?,
            "--batch" => a.batch = val.parse()?,
            "--patch" => a.patch = val.parse()?,
            "--lr" => a.lr = val.parse()?,
            "--val-groups" | "--val" => a.val_groups = val.parse()?,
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
    // Common MemBrain/Zenodo naming: `<tomo>_patch_<k>` or `<tomo>_<idx>`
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
    for e in std::fs::read_dir(dir.join("imagesTr")).with_context(|| format!("missing imagesTr under {}", dir.display()))? {
        let p = e?.path();
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        if !name.ends_with(".nii.gz") && !name.ends_with(".nii") {
            continue;
        }
        let lab = name.replacen("_0000.nii", ".nii", 1);
        let lp = dir.join("labelsTr").join(&lab);
        if lp.exists() {
            out.push((p, lp));
        }
    }
    out.sort();
    Ok(out)
}

struct Patch {
    n: [usize; 3],
    img: Vec<f32>,
    lab: Vec<u8>,
}

fn read_patch(p: &(PathBuf, PathBuf)) -> Result<Patch> {
    let i = nifti::read(&p.0)?;
    let l = nifti::read(&p.1)?;
    if i.n != l.n {
        bail!("{}: image {:?} vs labels {:?}", p.0.display(), i.n, l.n);
    }
    let n = i.v.len() as f64;
    let m = i.v.iter().map(|&x| x as f64).sum::<f64>() / n;
    let s = (i.v.iter().map(|&x| (x as f64 - m).powi(2)).sum::<f64>() / n).sqrt().max(1e-6);
    Ok(Patch {
        n: i.n,
        img: i.v.iter().map(|&x| ((x as f64 - m) / s) as f32).collect(),
        lab: l.v.iter().map(|&x| x.round().clamp(0.0, 2.0) as u8).collect(),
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
    let mut store = SafetensorsStore::from_file(&tmp).overwrite(true);
    if half {
        store = store.with_to_adapter(burn_store::HalfPrecisionAdapter::new());
    }
    net.save_into(&mut store)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn load_segnet(cfg: &SegNetMConfig, path: &Path, dev: &Device) -> Result<TmvSegNetM> {
    let mut net = TmvSegNetM::new(cfg, dev);
    let mut store = SafetensorsStore::from_file(path);
    net.load_from(&mut store)?;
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
    eprintln!(
        "segnet_train | device={dev:?} | amp={amp_dt:?} | norm={:?} | widths={:?} | patch={}^3 | batch={} | steps={} | lr={}",
        a.norm, cfg.widths, a.patch, a.batch, a.steps, a.lr
    );

    let all = pairs(&a.data)?;
    if all.is_empty() {
        bail!("no training pairs found in {}", a.data.display());
    }

    // Group by specimen prefix so no tomogram leaks between train and val
    let mut groups: BTreeMap<String, Vec<(PathBuf, PathBuf)>> = BTreeMap::new();
    for pair in all {
        groups.entry(specimen_group(&pair.0)).or_default().push(pair);
    }
    let group_keys: Vec<String> = groups.keys().cloned().collect();
    let n_val_g = a.val_groups.min(group_keys.len().saturating_sub(1));
    let mut val_set: HashSet<String> = HashSet::new();
    if n_val_g > 0 {
        let stride = (group_keys.len() / n_val_g).max(1);
        for k in 0..n_val_g {
            val_set.insert(group_keys[(k * stride).min(group_keys.len() - 1)].clone());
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

    // Preload all patches in parallel into RAM (~11 GB for Zenodo 15089686; ~12 s on 12 cores).
    let t_load = Instant::now();
    let train_loaded: Arc<Vec<Patch>> = Arc::new(
        train_pairs
            .par_iter()
            .filter_map(|p| read_patch(p).ok())
            .collect(),
    );
    let val_loaded: Vec<Patch> = val_pairs.par_iter().filter_map(|p| read_patch(p).ok()).collect();
    eprintln!(
        "preloaded {} train + {} val patches in {:.1} s",
        train_loaded.len(),
        val_loaded.len(),
        t_load.elapsed().as_secs_f64()
    );
    if train_loaded.is_empty() {
        bail!("failed to load any training patches");
    }

    let p = a.patch;
    let heads = cfg.heads;
    let (tx, rx) = sync_channel::<(Vec<f32>, Vec<Vec<u8>>)>(4 * a.batch + 8);
    for w in 0..a.workers {
        let tx = tx.clone();
        let tr = train_loaded.clone();
        std::thread::spawn(move || {
            let mut rng = augment::Rng(
                0x9E37_79B9_7F4A_7C15
                    ^ ((w as u64 + 1) * 0x1234_5678_9ABC_DEF1)
                    ^ std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap()
                        .as_nanos() as u64,
            );
            loop {
                let patch = &tr[rng.below(tr.len())];
                let (x, l) = augment::sample(&patch.img, &patch.lab, patch.n, p, &mut rng);
                let mut ys = vec![l];
                for h in 1..heads {
                    ys.push(augment::halve(&ys[h - 1], p >> (h - 1)));
                }
                if tx.send((x, ys)).is_err() {
                    return;
                }
            }
        });
    }
    drop(tx);

    // Prepare unaugmented center crops for validation
    let val_crops: Vec<(Vec<f32>, Vec<u8>)> = val_loaded
        .iter()
        .take(24)
        .map(|pt| {
            let o: [isize; 3] = std::array::from_fn(|i| (pt.n[i] as isize - p as isize) / 2);
            let vol = tifmrcview_lib::wedge::Vol { n: pt.n, v: tifmrcview_lib::bigbuf::Buf::Mem(pt.img.clone()) };
            let x = vol.cube(o, [p; 3]);
            let lv = tifmrcview_lib::wedge::Vol { n: pt.n, v: tifmrcview_lib::bigbuf::Buf::Mem(pt.lab.iter().map(|&v| v as f32).collect()) };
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

    let mut net = match &a.resume {
        Some(r) => {
            let n = load_segnet(&cfg, r, &ad)?;
            eprintln!("resumed from {}", r.display());
            n
        }
        None => TmvSegNetM::new(&cfg, &ad),
    };
    eprintln!("TmvSegNetM params = {:.2}M ({:.1} MB fp16)", net.num_params() as f64 / 1e6, net.num_params() as f64 * 2.0 / 1048576.0);

    let mut opt = conv_grad::adamw(a.weight_decay);
    let mut scaler = LossScaler::new();
    let weights = [1.0f32, 0.5, 0.25, 0.125];
    let wsum: f32 = weights[..heads].iter().sum();
    let total = if a.bench > 0 { a.start + a.bench } else { a.steps };

    let (mut avg_loss, mut t_data, mut t_step) = (0.0f32, 0.0f64, 0.0f64);
    let mut best_sd = 0.0f64;
    let t0 = Instant::now();

    for step in a.start..total {
        let td = Instant::now();
        let mut bx = Vec::with_capacity(a.batch * p * p * p);
        let mut by: Vec<Vec<u8>> = vec![vec![]; heads];
        for _ in 0..a.batch {
            let (xi, yi) = rx.recv().expect("augment workers stopped");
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
            let mut l = membrane::net::loss(o.clone(), y.clone());
            if h == a.skel_level && a.skel > 0.0 {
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
        avg_loss = if step == a.start { lv } else { avg_loss + 0.02 * (lv - avg_loss) };

        let grads = scaler.scale(loss).backward();
        let gp = GradientsParams::from_grads(grads, &net);
        // Linear warmup (first 200 steps) + cosine decay to 1e-5
        let progress = (step as f64 / a.steps.max(1) as f64).clamp(0.0, 1.0);
        let lr = if step < 200 {
            a.lr * ((step + 1) as f64 / 200.0)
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
            let valid = net.valid();
            let (mut sum_dice, mut sum_sd2, mut sum_cl, mut n_ok) = (0.0f64, 0.0f64, 0.0f64, 0usize);
            for (vx, vl) in &val_crops {
                let xt = Tensor::<5>::from_data(TensorData::new(vx.clone(), [1, 1, p, p, p]), &dev);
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
            let d = sum_dice / n_ok.max(1) as f64;
            let sd2 = sum_sd2 / n_ok.max(1) as f64;
            let cl = sum_cl / n_ok.max(1) as f64;
            eprintln!(
                ">>> VAL step {}: Dice={:.4} | SurfaceDice@2nm={:.4} | clDice={:.4} (best SD@2nm={:.4})",
                step + 1,
                d,
                sd2,
                cl,
                best_sd.max(sd2)
            );
            // Append structured validation record for paper curves & audit
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(a.out.with_extension("metrics.jsonl"))
            {
                use std::io::Write;
                let _ = writeln!(
                    f,
                    "{{\"step\":{},\"ema_loss\":{:.5},\"lr\":{:.7},\"dice\":{:.5},\"surface_dice_2nm\":{:.5},\"cl_dice\":{:.5},\"minutes\":{:.2}}}",
                    step + 1,
                    avg_loss,
                    lr,
                    d,
                    sd2,
                    cl,
                    t0.elapsed().as_secs_f64() / 60.0
                );
            }
            save_segnet(&valid, &a.out, false)?;
            let step_file = a.out.with_extension("step");
            std::fs::write(&step_file, format!("{}\n", step + 1))?;
            mirror_backup(&a.out, &a.save_dir);
            mirror_backup(&step_file, &a.save_dir);
            if sd2 > best_sd {
                best_sd = sd2;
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
