//! A local copy of the part of a remote reconstruction project that
//! averaging needs. An image opened over SSH is cached on its own, without
//! the dataset (`*.tomo.json`) beside it, so subtomogram averaging could
//! neither find the tilt angles nor go back to the unprocessed tomogram and
//! tilt series, and averaged the processed (denoised, deconvolved) image
//! itself. Here the dataset that lists the image, its full tomograms and its
//! tilt series are fetched into a folder laid out like the project
//! (`<mirror>/2_tomograms/…`), the image is put in its place, and its label
//! files go beside it; the usual tracing then works on the copy.
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::project_dirs::{STEPS, TOMOGRAMS};

/// Larger datasets are not datasets of ours.
const DATASET_MOST: u64 = 64 << 20;

pub struct Transfer<'a> {
    pub done: &'a AtomicU64,
    pub total: &'a AtomicU64,
    pub cancelled: &'a AtomicBool,
}

/// The project folder of a file of a step folder (`<root>/3_clean/x.mrc`),
/// else the file's own folder.
fn root_of(remote: &Path) -> PathBuf {
    let dir = remote.parent().unwrap_or(Path::new("/"));
    match dir.file_name().and_then(|n| n.to_str()) {
        Some(n) if STEPS.contains(&n) => dir.parent().unwrap_or(dir).to_path_buf(),
        _ => dir.to_path_buf(),
    }
}

/// Where a remote file of the project goes in the mirror: by its place under
/// the project folder, else (a path recorded before the folder moved) by its
/// step folder and name.
fn placed(mirror: &Path, root: &Path, remote: &Path) -> Option<PathBuf> {
    if let Ok(rel) = remote.strip_prefix(root) {
        return Some(mirror.join(rel));
    }
    let name = remote.file_name()?;
    let step = remote.parent().and_then(|d| d.file_name()).and_then(|n| n.to_str()).filter(|n| STEPS.contains(n));
    Some(match step {
        Some(s) => mirror.join(s).join(name),
        None => mirror.join(name),
    })
}

fn read_small(sftp: &ssh2::Sftp, path: &Path, most: u64) -> Result<Vec<u8>> {
    let mut f = sftp.open(path)?;
    let mut bytes = vec![];
    (&mut f).take(most + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > most {
        bail!("文件太大");
    }
    Ok(bytes)
}

/// The dataset that lists the file called `name`: in its folder and in the
/// project's `2_tomograms/`.
fn dataset_of(sftp: &ssh2::Sftp, remote: &Path, root: &Path) -> Result<Option<(PathBuf, Value)>> {
    let name = remote.file_name().context("缺少文件名")?;
    let mut dirs = vec![remote.parent().unwrap_or(Path::new("/")).to_path_buf()];
    let t = root.join(TOMOGRAMS);
    if !dirs.contains(&t) {
        dirs.push(t);
    }
    for dir in dirs {
        let Ok(list) = sftp.readdir(&dir) else { continue };
        let mut files: Vec<(PathBuf, u64)> = list
            .into_iter()
            .filter(|(p, s)| s.is_file() && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(".tomo.json")))
            .map(|(p, s)| (p, s.size.unwrap_or(0)))
            .collect();
        // The dataset named like the file first (`tomo_X.tomo.json` for `tomo_X_sart3_….mrc`).
        let stem = name.to_string_lossy().to_string();
        files.sort_by_key(|(p, _)| {
            let n = p.file_name().unwrap().to_string_lossy();
            std::cmp::Reverse(if stem.starts_with(n.trim_end_matches(".tomo.json")) { n.len() } else { 0 })
        });
        for (p, size) in files {
            if size > DATASET_MOST {
                continue;
            }
            let Ok(bytes) = read_small(sftp, &p, DATASET_MOST) else { continue };
            let Ok(d) = serde_json::from_slice::<Value>(&bytes) else { continue };
            let lists = d["tomograms"].as_array().is_some_and(|ts| ts.iter().any(|t| t["path"].as_str().and_then(|s| Path::new(s).file_name()) == Some(name)));
            if lists {
                return Ok(Some((p, d)));
            }
        }
    }
    Ok(None)
}

/// The remote files averaging needs besides the image: the dataset, its
/// full tomograms (of the image's bin, else all) and the tilt series.
fn needed(dataset: &Path, d: &Value, name: &std::ffi::OsStr) -> Vec<PathBuf> {
    let ts = d["tomograms"].as_array().cloned().unwrap_or_default();
    let bin = ts.iter().find(|t| t["path"].as_str().and_then(|s| Path::new(s).file_name()) == Some(name)).and_then(|t| t["bin"].as_u64());
    let full: Vec<&Value> = ts.iter().filter(|t| t["kind"] == "full").collect();
    let same: Vec<&Value> = full.iter().copied().filter(|t| bin.is_some() && t["bin"].as_u64() == bin).collect();
    let mut out = vec![dataset.to_path_buf()];
    for t in if same.is_empty() { full } else { same } {
        if let Some(p) = t["path"].as_str() {
            out.push(PathBuf::from(p));
        }
    }
    if let Some(s) = d["stack"].as_str() {
        out.push(PathBuf::from(s));
    }
    out.retain(|p| p.file_name() != Some(name));
    out.dedup();
    out
}

/// `remote` into `local` unless the copy there has its size and time.
fn fetch(sftp: &ssh2::Sftp, remote: &Path, local: &Path, t: &Transfer) -> Result<()> {
    let st = sftp.stat(remote).with_context(|| format!("服务器上找不到 {}", remote.display()))?;
    let size = st.size.unwrap_or(0);
    let stamp = local.with_extension(format!("{}.ssh-stamp", local.extension().and_then(|e| e.to_str()).unwrap_or("")));
    let version = json!({"size": size, "modified": st.mtime});
    if st.mtime.is_some()
        && local.metadata().is_ok_and(|m| m.len() == size)
        && std::fs::read(&stamp).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()) == Some(version.clone())
    {
        t.done.fetch_add(size, Ordering::Relaxed);
        return Ok(());
    }
    std::fs::create_dir_all(local.parent().context("缓存目录")?)?;
    let partial = local.with_extension("ssh-part");
    let run = || -> Result<()> {
        let mut input = sftp.open(remote)?;
        let mut output = std::fs::File::create(&partial)?;
        let mut buf = vec![0; 256 * 1024];
        loop {
            if t.cancelled.load(Ordering::Relaxed) {
                bail!("传输已取消");
            }
            let n = input.read(&mut buf).context("传输中断，请重试")?;
            if n == 0 {
                break;
            }
            output.write_all(&buf[..n])?;
            t.done.fetch_add(n as u64, Ordering::Relaxed);
        }
        output.sync_all()?;
        Ok(())
    };
    if let Err(e) = run() {
        let _ = std::fs::remove_file(&partial);
        return Err(e);
    }
    let _ = std::fs::remove_file(local);
    std::fs::rename(&partial, local)?;
    std::fs::write(&stamp, serde_json::to_vec(&version)?)?;
    Ok(())
}

/// `from` at `to` (a hard link where it can be, else a copy), unless `to`
/// already has its size.
fn place_image(from: &Path, to: &Path) -> Result<()> {
    let len = from.metadata().with_context(|| format!("本机缓存里没有 {}", from.display()))?.len();
    if to.metadata().is_ok_and(|m| m.len() == len) {
        return Ok(());
    }
    std::fs::create_dir_all(to.parent().context("缓存目录")?)?;
    let _ = std::fs::remove_file(to);
    if std::fs::hard_link(from, to).is_err() {
        std::fs::copy(from, to)?;
    }
    Ok(())
}

/// The label files of `image` (`<name>.labels…`) beside `to`, where they
/// are newer than the ones there.
fn carry_labels(image: &Path, to: &Path) -> Result<usize> {
    let (Some(dir), Some(name), Some(into), Some(to_name)) = (image.parent(), image.file_name(), to.parent(), to.file_name()) else { return Ok(0) };
    let prefix = format!("{}.labels", name.to_string_lossy());
    let mut n = 0;
    for e in std::fs::read_dir(dir)?.flatten() {
        let f = e.file_name().to_string_lossy().to_string();
        let Some(rest) = f.strip_prefix(&prefix) else { continue };
        let target = into.join(format!("{}.labels{rest}", to_name.to_string_lossy()));
        let newer = |p: &Path| p.metadata().and_then(|m| m.modified()).ok();
        if newer(&target).is_none_or(|t| newer(&e.path()).is_some_and(|s| s > t)) {
            std::fs::copy(e.path(), &target)?;
            n += 1;
        }
    }
    Ok(n)
}

/// Mirrors what averaging the remote `remote` (cached at `local`) needs
/// into `<cache>/mirror/<project>/`. Returns the image's path there.
pub fn mirror(sftp: &ssh2::Sftp, server: &str, remote: &Path, local: &Path, cache: &Path, t: &Transfer) -> Result<Value> {
    t.cancelled.store(false, Ordering::Relaxed);
    let name = remote.file_name().context("缺少文件名")?;
    let root = root_of(remote);
    let Some((dataset, d)) = dataset_of(sftp, remote, &root)? else {
        bail!("服务器上没有找到列出 {} 的数据集（*.tomo.json），无法回到原始断层图和倾转图平均", name.to_string_lossy());
    };
    let key = super::digest(format!("{server}\n{}", root.display()).as_bytes());
    let mirror = cache.join("mirror").join(&key[..16]);
    let files = needed(&dataset, &d, name);
    let mut sizes = vec![];
    for f in &files {
        sizes.push(sftp.stat(f).ok().and_then(|s| s.size).unwrap_or(0));
    }
    t.done.store(0, Ordering::Relaxed);
    t.total.store(sizes.iter().sum(), Ordering::Relaxed);
    let mut fetched = vec![];
    for f in &files {
        let Some(to) = placed(&mirror, &root, f) else { continue };
        fetch(sftp, f, &to, t)?;
        fetched.push(to.to_string_lossy().into_owned());
    }
    let image = placed(&mirror, &root, remote).context("无法放置图像")?;
    place_image(local, &image)?;
    let labels = carry_labels(local, &image)?;
    Ok(json!({"path": image.to_string_lossy(), "project": mirror.to_string_lossy(), "fetched": fetched, "labels": labels}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_of_a_step_folder_keeps_its_place() {
        let root = root_of(Path::new("/p/3_clean/a_wedge.mrc"));
        assert_eq!(root, Path::new("/p"));
        assert_eq!(root_of(Path::new("/q/a.mrc")), Path::new("/q"));
        let m = Path::new("/m");
        assert_eq!(placed(m, &root, Path::new("/p/2_tomograms/a.mrc")).unwrap(), Path::new("/m/2_tomograms/a.mrc"));
        // Recorded before the project moved.
        assert_eq!(placed(m, &root, Path::new("/old/1_motion/a.mrc")).unwrap(), Path::new("/m/1_motion/a.mrc"));
    }

    #[test]
    fn the_full_tomogram_of_the_images_bin_and_the_series_are_needed() {
        let d = json!({"stack": "/p/1_motion/a.mrc", "tomograms": [
            {"path": "/p/2_tomograms/a_b4.mrc", "kind": "full", "bin": 4},
            {"path": "/p/2_tomograms/a_b8.mrc", "kind": "full", "bin": 8},
            {"path": "/p/2_tomograms/a_b4_even.mrc", "kind": "even", "bin": 4},
            {"path": "/p/3_clean/a_b4_wedge_deconv.mrc", "kind": "deconvolved", "bin": 4}]});
        let n = needed(Path::new("/p/2_tomograms/a.tomo.json"), &d, std::ffi::OsStr::new("a_b4_wedge_deconv.mrc"));
        assert_eq!(n, ["/p/2_tomograms/a.tomo.json", "/p/2_tomograms/a_b4.mrc", "/p/1_motion/a.mrc"].map(PathBuf::from));
    }

    #[test]
    fn labels_go_beside_the_mirrored_image() {
        let dir = tempfile::tempdir().unwrap();
        let img = dir.path().join("ssh-x").join("a.mrc");
        std::fs::create_dir_all(img.parent().unwrap()).unwrap();
        std::fs::write(&img, b"0123").unwrap();
        std::fs::write(dir.path().join("ssh-x/a.mrc.labels.tif"), b"L").unwrap();
        std::fs::write(dir.path().join("ssh-x/ab.mrc.labels.tif"), b"other").unwrap();
        let to = dir.path().join("m/3_clean/a.mrc");
        place_image(&img, &to).unwrap();
        assert_eq!(carry_labels(&img, &to).unwrap(), 1);
        assert_eq!(std::fs::read(dir.path().join("m/3_clean/a.mrc.labels.tif")).unwrap(), b"L");
        // Not again while the copy is as new.
        assert_eq!(carry_labels(&img, &to).unwrap(), 0);
    }
}
