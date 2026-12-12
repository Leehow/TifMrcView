//! A single-particle project: a folder `tifmrcview-spa` next to the
//! micrographs (or movies) holding `spa.json` (this struct), the picks, the
//! particle stack with its metadata, and every map. Each step reads what
//! the previous ones left and records its outputs here.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use super::class2d::{self, Class2dParams};
use super::data::{self, Optics, Particle, Stack, StackWriter};
use super::pick::{self, PickParams};
use super::refine::{self, InitialParams, Map, RefineParams};
use super::{check_cancel, discover, extract, post, Progress};
use crate::image::OpenImage;

pub const DIR: &str = "tifmrcview-spa";

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MicCtf {
    pub df1: f64,
    pub df2: f64,
    pub angle: f64,
    pub score: f64,
    pub fit_res: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Mic {
    /// The micrograph (after motion correction when the inputs are movies).
    pub path: String,
    /// The movie it came from.
    #[serde(default)]
    pub movie: Option<String>,
    pub width: usize,
    pub height: usize,
    #[serde(default)]
    pub ctf: Option<MicCtf>,
    #[serde(default)]
    pub picks: usize,
    /// Left out of picking and extraction.
    #[serde(default)]
    pub excluded: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StackInfo {
    pub path: String,
    pub box_px: usize,
    pub pixel_a: f64,
    pub count: usize,
    pub star: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Class2dInfo {
    pub path: String,
    pub box_px: usize,
    pub pixel_a: f64,
    pub counts: Vec<usize>,
    pub scores: Vec<f32>,
    /// Resolution of each average (even/odd FRC), Å.
    #[serde(default)]
    pub res: Vec<f64>,
    /// Mean even/odd FRC from 20 Å to Nyquist (what the default choice uses).
    #[serde(default)]
    pub quality: Vec<f64>,
    pub selected: Vec<usize>,
    pub params: Class2dParams,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MapInfo {
    pub path: String,
    pub box_px: usize,
    pub pixel_a: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefineInfo {
    pub map: String,
    pub sharpened: String,
    pub half1: String,
    pub half2: String,
    pub mask: String,
    pub star: String,
    pub box_px: usize,
    pub pixel_a: f64,
    pub particles: usize,
    pub res: f64,
    pub res_masked: f64,
    pub bfactor: f64,
    pub fsc: Vec<f64>,
    pub fsc_masked: Vec<f64>,
    pub history: Vec<refine::Iteration>,
    pub params: RefineParams,
    pub backend: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Project {
    /// The project folder.
    pub dir: String,
    /// Where the micrographs or movies are.
    pub source: String,
    pub movies: bool,
    pub optics: Optics,
    /// Which optics fields came from the image header or a config file.
    /// Absent in a project saved before this existed: pixel and voltage were
    /// already chosen, so they count as known.
    #[serde(default = "optics_found_known")]
    pub optics_found: OpticsFound,
    /// ExposureDose from the config file, e⁻/Å² of one movie. Empty when
    /// no file gave a dose.
    #[serde(default)]
    pub dose_total: Option<f64>,
    /// The gain reference found beside the movies, multiplied into each
    /// frame by motion correction.
    #[serde(default)]
    pub gain: Option<String>,
    pub diameter_a: f64,
    pub mics: Vec<Mic>,
    #[serde(default)]
    pub pick: Option<PickParams>,
    #[serde(default)]
    pub stack: Option<StackInfo>,
    #[serde(default)]
    pub class2d: Option<Class2dInfo>,
    #[serde(default)]
    pub initial: Option<MapInfo>,
    #[serde(default)]
    pub refine: Option<RefineInfo>,
    /// Kinds of particle found on a few micrographs (one-click mode).
    #[serde(default)]
    pub discovery: Option<discover::Discovery>,
    /// Point group suggested by the 2D classes.
    #[serde(default)]
    pub symmetry: Option<discover::SymmetryGuess>,
}

const MIC_EXT: [&str; 6] = ["mrc", "mrcs", "tif", "tiff", "eer", "dm4"];

/// A gain reference by its name: `*.gain` (Falcon), or a name with gain,
/// CountRef or a Leginon `norm-` prefix.
fn looks_like_gain(p: &Path) -> bool {
    let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_lowercase();
    name.ends_with(".gain") || name.contains("gain") || name.contains("countref") || name.starts_with("norm-") || name.starts_with("norm_")
}

/// Pixel size, voltage, Cs and amplitude contrast: which of them were read
/// from the image or from a config file in the folder, and that file's name.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OpticsFound {
    pub pixel: bool,
    pub kv: bool,
    #[serde(default)]
    pub cs: bool,
    #[serde(default)]
    pub amplitude: bool,
    #[serde(default)]
    pub file: String,
}

fn optics_found_known() -> OpticsFound {
    OpticsFound {
        pixel: true,
        kv: true,
        cs: false,
        amplitude: false,
        file: String::new(),
    }
}

fn open_image(path: &str) -> Result<Arc<OpenImage>> {
    Ok(OpenImage::new(
        0,
        crate::formats::open(Path::new(path)).with_context(|| format!("打不开 {path}"))?,
        256 << 20,
    ))
}

/// The first plane of an image file as f32, with its size.
pub fn read_mic(path: &str) -> Result<(Vec<f32>, usize, usize)> {
    let img = open_image(path)?;
    let info = img.info().clone();
    let p = img.page(info.locate(0, 0, 0).0)?;
    let (w, h) = (p[0].w, p[0].h);
    let (lo, hi) = crate::ctf::clip_range(|i| p[0].data.get_f64(i) as f32, w * h);
    Ok((
        (0..w * h)
            .map(|i| crate::ctf::clip(p[0].data.get_f64(i) as f32, lo, hi))
            .collect(),
        w,
        h,
    ))
}

impl Project {
    pub fn file(dir: &str) -> PathBuf {
        Path::new(dir).join("spa.json")
    }

    pub fn path(&self, name: &str) -> String {
        Path::new(&self.dir).join(name).to_string_lossy().into()
    }

    pub fn save(&self) -> Result<()> {
        if std::env::var_os("TMV_SPA_SHARD").is_some()&&std::env::var_os("TMV_GPU_WORKER").is_some(){return Ok(());}
        let tmp = Project::file(&self.dir).with_extension("json.part");
        std::fs::write(&tmp, serde_json::to_vec_pretty(self)?)?;
        std::fs::rename(&tmp, Project::file(&self.dir))?;
        Ok(())
    }

    pub fn load(dir: &str) -> Result<Project> {
        let mut p: Project = serde_json::from_slice(
            &std::fs::read(Project::file(dir)).with_context(|| format!("没有单颗粒工程：{dir}"))?,
        )?;
        // The folder was moved (processed elsewhere and copied here).
        if p.dir != dir {
            let was = p.dir.clone();
            p = crate::relocate::relocate(p, &was, dir);
        }
        p.dir = dir.into();
        Ok(p)
    }

    /// The data folder of `source` (a folder, a file in it, or the project
    /// folder itself) and the project folder made for it.
    fn dirs(source: &str) -> (PathBuf, PathBuf) {
        let src = Path::new(source);
        let folder = if src.is_dir() {
            src.to_path_buf()
        } else {
            src.parent().map(Path::to_path_buf).unwrap_or_default()
        };
        let folder = if folder.file_name().is_some_and(|n| n == DIR) {
            folder.parent().unwrap().to_path_buf()
        } else {
            folder
        };
        let dir = std::env::var_os("TMV_OUTPUT_ROOT").map(PathBuf::from).unwrap_or_else(||folder.clone()).join(DIR);
        (folder, dir)
    }

    /// The project of a folder as saved, or None when there is none; nothing
    /// is made or written (the sidebar's list of processed results).
    pub fn peek(source: &str) -> Result<Option<Project>> {
        let (_, dir) = Project::dirs(source);
        let dir_s: String = dir.to_string_lossy().into();
        if !Project::file(&dir_s).exists() {
            return Ok(None);
        }
        Project::load(&dir_s).map(Some)
    }

    /// Opens the project of a folder (or of the folder of a file), creating
    /// it from the micrographs or movies found there.
    pub fn open(source: &str) -> Result<Project> {
        let (folder, dir) = Project::dirs(source);
        let dir_s: String = dir.to_string_lossy().into();
        if Project::file(&dir_s).exists() {
            let mut p = Project::load(&dir_s)?;
            // A config file added after the project was created fills only
            // the fields still unknown. Known values, including ones the
            // user typed, are left as they are. A project saved before this
            // field existed has pixel and voltage marked known and no file
            // name, so it is not rewritten.
            let missing = !p.optics_found.pixel || !p.optics_found.kv;
            let extras = !p.optics_found.file.is_empty()
                && (!p.optics_found.cs || !p.optics_found.amplitude || p.dose_total.is_none());
            if missing || extras {
                p.fill_optics(&folder);
            }
            return Ok(p);
        }
        let mut files: Vec<PathBuf> = std::fs::read_dir(&folder)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|x| x.to_str())
                        .is_some_and(|x| MIC_EXT.contains(&x.to_ascii_lowercase().as_str()))
            })
            .filter(|p| {
                // Skip motion-correction by-products.
                let s = p.file_stem().unwrap_or_default().to_string_lossy();
                !(s.ends_with("_even") || s.ends_with("_odd") || s.ends_with("_unweighted"))
            })
            .collect();
        files.sort();
        // A gain reference sits among the movies in many depositions; it is
        // not a movie.
        let (gains, rest): (Vec<PathBuf>, Vec<PathBuf>) = files.into_iter().partition(|p| looks_like_gain(p));
        files = rest;
        if files.is_empty() {
            bail!("文件夹里没有显微图或电影（MRC / TIFF / EER）");
        }
        // Movies: EER, or a first file with many frames.
        let first = files[0].to_string_lossy().to_string();
        let movies = files[0]
            .extension()
            .is_some_and(|x| x.eq_ignore_ascii_case("eer"))
            || {
                let img = open_image(&first)?;
                let i = img.info();
                i.size_z.max(i.size_t) > 2
            };
        let img = open_image(&first)?;
        let info = img.info().clone();
        let gain = if movies && gains.len() == 1 {
            Some(gains[0].to_string_lossy().into_owned())
        } else {
            if movies && gains.len() > 1 {
                eprintln!("several gain references beside the movies; none used");
            }
            None
        };
        // The header wins for pixel size. Voltage, Cs, amplitude and dose
        // come from a config file in this folder; what is missing stays
        // unknown so the workspace can ask.
        let cfg = super::optics::read(&folder, (info.width, info.height));
        let header_px = info
            .pixel_size
            .is_some()
            .then(|| crate::align::pixel_a(&info))
            .filter(|p| *p > 0.0);
        let pixel_a = header_px.or(cfg.pixel_a).unwrap_or(0.0);
        std::fs::create_dir_all(&dir)?;
        let mics = files
            .iter()
            .map(|f| Mic {
                path: f.to_string_lossy().into(),
                movie: movies.then(|| f.to_string_lossy().into()),
                width: info.width,
                height: info.height,
                ..Default::default()
            })
            .collect();
        let p = Project {
            dir: dir_s,
            source: folder.to_string_lossy().into(),
            movies,
            optics: Optics {
                pixel_a,
                kv: cfg.kv.unwrap_or(300.0),
                cs_mm: cfg.cs_mm.unwrap_or(2.7),
                amplitude: cfg.amplitude.unwrap_or(0.1),
            },
            optics_found: OpticsFound {
                pixel: header_px.is_some() || cfg.pixel_a.is_some(),
                kv: cfg.kv.is_some(),
                cs: cfg.cs_mm.is_some(),
                amplitude: cfg.amplitude.is_some(),
                file: cfg.file,
            },
            dose_total: cfg.dose_total,
            gain,
            diameter_a: 150.0,
            mics,
            pick: None,
            stack: None,
            class2d: None,
            initial: None,
            refine: None,
            discovery: None,
            symmetry: None,
        };
        p.save()?;
        Ok(p)
    }

    /// Fills optics fields that are still unknown from config files in `folder`.
    fn fill_optics(&mut self, folder: &Path) {
        let frame = self
            .mics
            .first()
            .map(|m| (m.width, m.height))
            .unwrap_or((0, 0));
        let cfg = super::optics::read(folder, frame);
        let mut changed = false;
        if !self.optics_found.pixel {
            if let Some(px) = cfg.pixel_a {
                self.optics.pixel_a = px;
                self.optics_found.pixel = true;
                changed = true;
            }
        }
        if !self.optics_found.kv {
            if let Some(kv) = cfg.kv {
                self.optics.kv = kv;
                self.optics_found.kv = true;
                changed = true;
            }
        }
        if !self.optics_found.cs {
            if let Some(cs) = cfg.cs_mm {
                self.optics.cs_mm = cs;
                self.optics_found.cs = true;
                changed = true;
            }
        }
        if !self.optics_found.amplitude {
            if let Some(a) = cfg.amplitude {
                self.optics.amplitude = a;
                self.optics_found.amplitude = true;
                changed = true;
            }
        }
        if self.dose_total.is_none() {
            if let Some(d) = cfg.dose_total {
                self.dose_total = Some(d);
                changed = true;
            }
        }
        if changed && self.optics_found.file.is_empty() && !cfg.file.is_empty() {
            self.optics_found.file = cfg.file;
        }
        if changed {
            let _ = self.save();
        }
    }

    fn picks_path(&self) -> PathBuf {
        Path::new(&self.dir).join("picks.json")
    }

    pub fn picks(&self) -> Result<Vec<Vec<[f32; 3]>>> {
        let p = self.picks_path();
        if !p.exists() {
            return Ok(vec![vec![]; self.mics.len()]);
        }
        Ok(serde_json::from_slice(&std::fs::read(p)?)?)
    }

    pub fn particles(&self) -> Result<Vec<Particle>> {
        Ok(serde_json::from_slice(
            &std::fs::read(self.path("particles.json")).context("还没有提取颗粒")?,
        )?)
    }

    fn save_particles(&self, parts: &[Particle]) -> Result<()> {
        std::fs::write(self.path("particles.json"), serde_json::to_vec(parts)?)?;
        Ok(())
    }
}

/// Motion correction of every movie (the cryo-ET package's
/// `motion::run`), dose-weighted sums written to `motion/`.
pub fn motion(p: &mut Project, params: &crate::motion::Params, progress: Progress) -> Result<()> {
    // One movie per GPU worker was slower than one process's own read-ahead
    // pipeline (measured for tilt series, `motion::series`): as there, only on request.
    if p.mics.len()>1&&params.backend!="cpu"&&crate::gpu_workers::enabled()&&std::env::var_os("TMV_MOVIE_WORKERS").is_some(){return parallel_mics(p,"motion",serde_json::to_value(params)?,0,progress);}
    if !p.movies {
        bail!("输入已是显微图，不需要运动校正");
    }
    let out_dir = Path::new(&p.dir).join("motion");
    std::fs::create_dir_all(&out_dir)?;
    let n = p.mics.len();
    let mut params = params.clone();
    if params.gain_path.is_none() {
        params.gain_path = p.gain.clone();
    }
    // What the project knows wins over headers that lack it (TIFF movies
    // carry no pixel size; motion would fall back to 1 Å/px).
    if params.pixel_a.is_none() && p.optics_found.pixel && p.optics.pixel_a > 0.0 {
        params.pixel_a = Some(p.optics.pixel_a);
    }
    if p.optics_found.kv {
        params.voltage_kv = p.optics.kv;
        params.voltage_auto = false;
    }
    if params.total_dose.is_none() && params.dose_per_frame.is_none() {
        params.total_dose = p.dose_total;
    }
    params.even_odd = false;
    params.unweighted = false;
    let movies: Vec<PathBuf> = p.mics.iter().map(|m| PathBuf::from(m.movie.clone().unwrap_or_else(|| m.path.clone()))).collect();
    let outs: Vec<PathBuf> = movies.iter().map(|m| out_dir.join(format!("{}.mrc", m.file_stem().unwrap_or_default().to_string_lossy()))).collect();
    // Movies already corrected are only measured; the rest go through the
    // batch pipeline that corrects tilt series (`motion::batch`).
    for i in 0..n {
        if outs[i].exists() {
            let (_, w, h) = read_mic(&outs[i].to_string_lossy())?;
            p.mics[i].width = w;
            p.mics[i].height = h;
            p.mics[i].path = outs[i].to_string_lossy().into();
        }
    }
    let jobs: Vec<Option<(&Path, &crate::motion::Params)>> = (0..n).map(|i| (!outs[i].exists()).then_some((movies[i].as_path(), &params))).collect();
    let label = |i: usize| format!("运动校正 {}/{}", i + 1, n);
    let mut first = true;
    crate::motion::batch::each(&jobs, &out_dir, &label, progress, |i, corrected| {
        let r = crate::motion::write(&outs[i].to_string_lossy(), corrected?, &params)?;
        // 1 Å/px is the placeholder motion uses when nothing knew the
        // pixel size: never let it replace a known value.
        let placeholder = params.pixel_a.is_none() && (r.pixel_a - 1.0).abs() < 1e-6;
        if r.pixel_a > 0.0 && !placeholder && (first || p.optics.pixel_a <= 1.0) {
            p.optics.pixel_a = r.pixel_a;
            p.optics_found.pixel = true;
        }
        first = false;
        p.mics[i].width = r.width;
        p.mics[i].height = r.height;
        p.mics[i].path = outs[i].to_string_lossy().into();
        progress("运动校正", i + 1, n);
        p.save()
    })?;
    progress("运动校正", n, n);
    Ok(())
}

/// Workers own per-micrograph products; the coordinator alone saves the
/// merged project. A shard must never replace the shared project.json.
fn parallel_mics(p:&mut Project,step:&str,params:serde_json::Value,n_fft:usize,progress:Progress)->Result<()>{
 let tasks:Vec<_>=p.mics.iter().map(|mic|{let mut shard=p.clone();shard.mics=vec![mic.clone()];serde_json::json!({"kind":"spa","project":shard,"step":step,"params":params,"nFft":n_fft})}).collect();
 let results=std::sync::Mutex::new(Vec::new());crate::gpu_workers::map(&tasks,progress,&|_|check_cancel(),&|i,r|results.lock().unwrap().push((i,r)))?;
 let mut results=results.into_inner().unwrap();results.sort_by_key(|r|r.0);
 for (i,r)in results{check_cancel()?;let mut shard:Project=serde_json::from_value(r?)?;anyhow::ensure!(shard.mics.len()==1,"GPU 微图结果数量无效");p.mics[i]=shard.mics.remove(0);if i==0{p.optics=shard.optics;p.optics_found=shard.optics_found;}}
 p.save()
}

/// CTF of every micrograph (`ctf::fit_region` on the whole image).
pub fn ctf(
    p: &mut Project,
    params: &crate::ctf::Params,
    n_fft: usize,
    progress: Progress,
) -> Result<()> {
    if p.mics.len()>1&&params.backend.as_deref()!=Some("cpu")&&crate::gpu_workers::enabled()&&std::env::var_os("TMV_MOVIE_WORKERS").is_some(){return parallel_mics(p,"ctf",serde_json::to_value(params)?,n_fft,progress);}
    if p.movies
        && p.mics
            .iter()
            .any(|m| m.movie.as_deref() == Some(m.path.as_str()))
    {
        bail!("请先做运动校正");
    }
    let n = p.mics.len();
    let mut params = params.clone();
    params.pixel_a = p.optics.pixel_a;
    p.optics.kv = params.voltage_kv;
    p.optics.cs_mm = params.cs_mm;
    p.optics.amplitude = params.amp_contrast;
    if params.voltage_kv > 0.0 {
        p.optics_found.kv = true;
    }
    if p.optics.pixel_a > 0.0 {
        p.optics_found.pixel = true;
    }
    p.optics_found.cs = true;
    p.optics_found.amplitude = true;
    // Micrographs of one size are fitted in batches, as the views of a
    // tilt series are (`ctf::fit_images`: spectra and grid search on the GPU
    // once for the batch); others one by one.
    const BATCH: usize = 32;
    let paths: Vec<String> = p.mics.iter().map(|m| m.path.clone()).collect();
    let size_of = |i: usize| -> Option<(usize, usize)> { open_image(&paths[i]).ok().map(|m| (m.info().width, m.info().height)) };
    let mut groups: Vec<((usize, usize), Vec<usize>)> = vec![];
    for i in 0..n {
        match size_of(i) {
            Some(s) => match groups.iter_mut().find(|g| g.0 == s) {
                Some(g) => g.1.push(i),
                None => groups.push((s, vec![i])),
            },
            None => {
                p.mics[i].ctf = None;
                p.mics[i].excluded = true;
                eprintln!("CTF {}: cannot open", p.mics[i].path);
            }
        }
    }
    let mut done = 0;
    for (_, idx) in groups {
        for chunk in idx.chunks(BATCH) {
            check_cancel()?;
            let imgs: Vec<Arc<OpenImage>> = chunk.iter().map(|&i| open_image(&paths[i])).collect::<Result<_>>()?;
            let before = done;
            let fits = crate::ctf::fit_images(&imgs, n_fft, &params, &|k, _| progress("CTF", (before + k).min(n), n));
            done += chunk.len();
            match fits {
                Ok((fits, _)) => {
                    for (&i, f) in chunk.iter().zip(fits) {
                        if f.score.is_finite() {
                            p.mics[i].ctf = Some(MicCtf { df1: f.df1, df2: f.df2, angle: f.angle, score: f.score, fit_res: f.fit_res });
                        } else {
                            p.mics[i].ctf = None;
                            p.mics[i].excluded = true;
                            eprintln!("CTF {}: no fit", p.mics[i].path);
                        }
                    }
                }
                Err(e) => {
                    check_cancel()?;
                    for &i in chunk {
                        p.mics[i].ctf = None;
                        p.mics[i].excluded = true;
                    }
                    eprintln!("CTF batch: {e}");
                }
            }
            progress("CTF", done, n);
        }
    }
    p.save()
}

/// Picks of one micrograph (for the preview).
pub fn pick_one(p: &Project, i: usize, params: &PickParams) -> Result<Vec<[f32; 3]>> {
    let m = p.mics.get(i).context("没有这张显微图")?;
    let (img, w, h) = read_mic(&m.path)?;
    let mut params = params.clone();
    params.diameter_a = p.diameter_a;
    if params.margin_a <= 0.0 {
        let (big, _) = extract::boxes(p.diameter_a, p.optics.pixel_a, 256);
        params.margin_a = big as f64 / 2.0 * p.optics.pixel_a;
    }
    Ok(pick::pick(&img, w, h, p.optics.pixel_a, &params))
}

pub fn pick_all(p: &mut Project, params: &PickParams, progress: Progress) -> Result<usize> {
    #[cfg(feature="pro")] crate::compute::cpu_stage("单颗粒拾取", "CPU 多尺度筛选与去重");
    let n = p.mics.len();
    let mut all = vec![];
    for i in 0..n {
        check_cancel()?;
        let picks = if p.mics[i].excluded {
            vec![]
        } else {
            pick_one(p, i, params)?
        };
        p.mics[i].picks = picks.len();
        all.push(picks);
        progress("挑选颗粒", i + 1, n);
    }
    std::fs::write(p.picks_path(), serde_json::to_vec(&all)?)?;
    p.pick = Some(params.clone());
    p.save()?;
    Ok(all.iter().map(Vec::len).sum())
}

/// Drops picks whose SAM 2.1 outline is clearly not one particle: more
/// than 1.5× the particle's size (clumps, overlaps, ice) or under 0.6×
/// (fragments, specks). Each micrograph is binned to about 1024 pixels and
/// smoothed; picks SAM cannot outline are kept. Returns the picks left.
pub fn sam_filter(
    p: &mut Project,
    outline: discover::Outliner,
    progress: Progress,
) -> Result<usize> {
    let mut picks = p.picks()?;
    // The particle's own size: the box diameter is the kind's size × 1.3.
    let size_a = p.diameter_a / 1.3;
    let n = p.mics.len();
    let (mut dropped, mut outlined, mut total) = (0usize, 0usize, 0usize);
    for i in 0..n {
        check_cancel()?;
        if p.mics[i].excluded || picks[i].is_empty() {
            continue;
        }
        let (img, w, h) = read_mic(&p.mics[i].path)?;
        let f = (w.max(h) as f64 / 1024.0).ceil().max(1.0) as usize;
        let (small, sw, sh) = super::pick::bin(&img, w, h, f);
        let small = super::pick::gauss(&small, sw, sh, 1.0);
        let want = size_a / (p.optics.pixel_a * f as f64);
        let pts: Vec<[f32; 2]> = picks[i]
            .iter()
            .map(|q| [q[0] / f as f32, q[1] / f as f32])
            .collect();
        let sizes = outline(&small, sw, sh, &pts)?;
        let before = picks[i].len();
        total += before;
        let mut keep = sizes.iter().map(|d| match d {
            Some(d) => *d >= 0.6 * want && *d <= 1.5 * want,
            None => true,
        });
        outlined += sizes.iter().filter(|d| d.is_some()).count();
        picks[i].retain(|_| keep.next().unwrap_or(true));
        dropped += before - picks[i].len();
        p.mics[i].picks = picks[i].len();
        progress("SAM 筛选颗粒", i + 1, n);
    }
    eprintln!("SAM filter: {total} picks, {outlined} outlined, {dropped} dropped");
    std::fs::write(p.picks_path(), serde_json::to_vec(&picks)?)?;
    p.save()?;
    Ok(total - dropped)
}

/// Extracts every pick into `particles.mrcs` (+ `particles.json`, `particles.star`).
pub fn extract_all(
    p: &mut Project,
    max_box: usize,
    invert: bool,
    progress: Progress,
) -> Result<StackInfo> {
    #[cfg(feature="pro")] crate::compute::cpu_stage("单颗粒提取与归一化", "CPU 读取局部粒子并写入粒子堆栈");
    let picks = p.picks()?;
    if picks.iter().all(Vec::is_empty) {
        bail!("还没有挑选颗粒");
    }
    let (big, out) = extract::boxes(p.diameter_a, p.optics.pixel_a, max_box);
    let px_out = p.optics.pixel_a * big as f64 / out as f64;
    let path = p.path("particles.mrcs");
    let mut w = StackWriter::create(Path::new(&path), out, px_out, "TifMrcView Pro: particles")?;
    let mut parts = vec![];
    let n = p.mics.len();
    for (i, m) in p.mics.iter().enumerate() {
        check_cancel()?;
        if m.excluded || picks[i].is_empty() {
            continue;
        }
        let Some(c) = &m.ctf else {
            bail!("{} 没有 CTF，请先做 CTF 或排除它", m.path)
        };
        let (img, iw, ih) = read_mic(&m.path)?;
        let xy: Vec<[f32; 2]> = picks[i].iter().map(|q| [q[0], q[1]]).collect();
        let boxes = extract::particles(&img, iw, ih, &xy, big, out, p.diameter_a / px_out, invert)?;
        for (b, q) in boxes.iter().zip(&picks[i]) {
            w.push(b)?;
            parts.push(Particle {
                mic: i as u32,
                x: q[0],
                y: q[1],
                df1: c.df1 as f32,
                df2: c.df2 as f32,
                angle: c.angle as f32,
                fom: q[2],
                class2d: -1,
                ..Default::default()
            });
        }
        progress("提取颗粒", i + 1, n);
    }
    let count = w.finish()?;
    p.save_particles(&parts)?;
    let star = p.path("particles.star");
    write_star(p, &parts, &path, out, px_out, None, false, Path::new(&star))?;
    let info = StackInfo {
        path,
        box_px: out,
        pixel_a: px_out,
        count,
        star,
    };
    p.stack = Some(info.clone());
    p.class2d = None;
    p.initial = None;
    p.refine = None;
    p.save()?;
    Ok(info)
}

fn stack_of(p: &Project) -> Result<Stack> {
    let s = p.stack.as_ref().context("还没有提取颗粒")?;
    Stack::open(&s.path)
}

/// Particles to use: those in the selected 2D classes, or all.
pub fn selected(p: &Project, parts: &[Particle]) -> Vec<usize> {
    match &p.class2d {
        Some(c) if !c.selected.is_empty() => (0..parts.len())
            .filter(|&i| parts[i].class2d >= 0 && c.selected.contains(&(parts[i].class2d as usize)))
            .collect(),
        _ => (0..parts.len()).collect(),
    }
}

pub fn class2d(p: &mut Project, params: &Class2dParams, progress: Progress) -> Result<Class2dInfo> {
    let stack = stack_of(p)?;
    let mut parts = p.particles()?;
    let ids: Vec<usize> = (0..parts.len()).collect();
    let r = class2d::run(
        &stack,
        &mut parts,
        &ids,
        &p.optics,
        p.diameter_a,
        params,
        progress,
    )?;
    let path = p.path("class2d.mrcs");
    let mut all = vec![];
    for a in &r.averages {
        all.extend_from_slice(a);
    }
    data::write_mrc(
        Path::new(&path),
        &all,
        [r.b, r.b, r.averages.len()],
        r.pixel_a,
        "TifMrcView Pro: 2D classes",
    )?;
    p.save_particles(&parts)?;
    // The sharp classes are kept by default; the user can change the choice.
    let selected = class2d::auto_select(&r.counts, &r.quality, 0.6);
    let info = Class2dInfo {
        path,
        box_px: r.b,
        pixel_a: r.pixel_a,
        counts: r.counts,
        scores: r.scores,
        res: r.res,
        quality: r.quality,
        selected,
        params: params.clone(),
    };
    p.class2d = Some(info.clone());
    p.save()?;
    Ok(info)
}

pub fn select(p: &mut Project, classes: Vec<usize>) -> Result<usize> {
    let c = p.class2d.as_mut().context("还没有二维分类")?;
    c.selected = classes;
    let parts = p.particles()?;
    let n = selected(p, &parts).len();
    p.save()?;
    Ok(n)
}

pub fn initial(p: &mut Project, params: &InitialParams, progress: Progress) -> Result<MapInfo> {
    let stack = stack_of(p)?;
    let mut parts = p.particles()?;
    let ids = selected(p, &parts);
    let m = refine::initial(
        &stack,
        &mut parts,
        &ids,
        &p.optics,
        p.diameter_a,
        params,
        progress,
    )?;
    let path = p.path("initial.mrc");
    data::write_mrc(
        Path::new(&path),
        &m.v,
        [m.b; 3],
        m.px,
        "TifMrcView Pro: ab initio model",
    )?;
    p.save_particles(&parts)?;
    let info = MapInfo {
        path,
        box_px: m.b,
        pixel_a: m.px,
    };
    p.initial = Some(info.clone());
    p.save()?;
    Ok(info)
}

/// Mirrors the initial model (the hand cannot be told from projections).
pub fn flip_initial(p: &mut Project) -> Result<()> {
    let info = p.initial.clone().context("还没有初始模型")?;
    let (v, dims, px) = data::read_volume(&info.path)?;
    let f = post::flip_hand(&v, dims[0]);
    data::write_mrc(
        Path::new(&info.path),
        &f,
        dims,
        px,
        "TifMrcView Pro: ab initio model (hand flipped)",
    )
}

pub fn refine(
    p: &mut Project,
    params: &RefineParams,
    reference: Option<&str>,
    progress: Progress,
) -> Result<RefineInfo> {
    let stack = stack_of(p)?;
    let mut parts = p.particles()?;
    let ids = selected(p, &parts);
    let start_path = match reference {
        Some(r) => r.to_string(),
        None => p
            .initial
            .as_ref()
            .context("需要初始模型或参考图")?
            .path
            .clone(),
    };
    let (v, dims, px) = data::read_volume(&start_path)?;
    if dims[0] != dims[1] || dims[1] != dims[2] {
        bail!("参考图应为立方体");
    }
    let start = Map { b: dims[0], px, v };
    let r = refine::refine(
        &stack,
        &mut parts,
        &ids,
        &p.optics,
        p.diameter_a,
        &start,
        params,
        progress,
    )?;
    let b = r.full.b;
    let px = r.full.px;
    let mask = post::auto_mask(&r.full.v, b, px, p.diameter_a / 2.0 / px * 1.2);
    let (sharp, s) = post::sharpen(&r.half1.v, &r.half2.v, &mask, b, px, None);
    let names = [
        "refine_map.mrc",
        "refine_sharp.mrc",
        "refine_half1.mrc",
        "refine_half2.mrc",
        "refine_mask.mrc",
    ];
    for (name, v, label) in [
        (names[0], &r.full.v, "TifMrcView Pro: refined map"),
        (names[1], &sharp, "TifMrcView Pro: sharpened map"),
        (names[2], &r.half1.v, "TifMrcView Pro: half map 1"),
        (names[3], &r.half2.v, "TifMrcView Pro: half map 2"),
        (names[4], &mask, "TifMrcView Pro: mask"),
    ] {
        data::write_mrc(Path::new(&p.path(name)), v, [b; 3], px, label)?;
    }
    p.save_particles(&parts)?;
    let star = p.path("refine.star");
    let stack_path = p.stack.as_ref().unwrap().path.clone();
    let used: Vec<Particle> = ids.iter().map(|&i| parts[i].clone()).collect();
    let idx: Vec<usize> = ids.clone();
    write_star(
        p,
        &used,
        &stack_path,
        b,
        px,
        Some(&idx),
        true,
        Path::new(&star),
    )?;
    let info = RefineInfo {
        map: p.path(names[0]),
        sharpened: p.path(names[1]),
        half1: p.path(names[2]),
        half2: p.path(names[3]),
        mask: p.path(names[4]),
        star,
        box_px: b,
        pixel_a: px,
        particles: ids.len(),
        res: r.res,
        res_masked: s.res_masked,
        bfactor: s.bfactor,
        fsc: r.fsc,
        fsc_masked: s.fsc_masked,
        history: r.history,
        params: RefineParams {
            symmetry: r.symmetry.clone(),
            ..params.clone()
        },
        backend: super::score::backend().into(),
    };
    p.refine = Some(info.clone());
    p.save()?;
    Ok(info)
}

/// RELION 3.1-style STAR file (optics group + particles). `index` maps
/// rows to stack positions when only some particles are written;
/// `oriented` adds the angles, origins and half sets of the refinement.
pub fn write_star(
    p: &Project,
    parts: &[Particle],
    stack: &str,
    b: usize,
    px: f64,
    index: Option<&[usize]>,
    oriented: bool,
    out: &Path,
) -> Result<()> {
    use std::fmt::Write as _;
    let o = &p.optics;
    let mut s = String::new();
    writeln!(s, "# TifMrcView Pro\n\ndata_optics\n\nloop_\n_rlnOpticsGroup #1\n_rlnOpticsGroupName #2\n_rlnAmplitudeContrast #3\n_rlnSphericalAberration #4\n_rlnVoltage #5\n_rlnImagePixelSize #6\n_rlnImageSize #7\n_rlnImageDimensionality #8")?;
    writeln!(
        s,
        "1 opticsGroup1 {:.4} {:.3} {:.1} {:.5} {} 2\n",
        o.amplitude, o.cs_mm, o.kv, px, b
    )?;
    writeln!(s, "\ndata_particles\n\nloop_\n_rlnCoordinateX #1\n_rlnCoordinateY #2\n_rlnMicrographName #3\n_rlnImageName #4\n_rlnDefocusU #5\n_rlnDefocusV #6\n_rlnDefocusAngle #7\n_rlnOpticsGroup #8\n_rlnAutopickFigureOfMerit #9\n_rlnClassNumber #10")?;
    if oriented {
        writeln!(s, "_rlnAngleRot #11\n_rlnAngleTilt #12\n_rlnAnglePsi #13\n_rlnOriginXAngst #14\n_rlnOriginYAngst #15\n_rlnRandomSubset #16")?;
    }
    let stack_name = Path::new(stack)
        .file_name()
        .unwrap_or_default()
        .to_string_lossy();
    for (row, q) in parts.iter().enumerate() {
        let i = index.map(|ix| ix[row]).unwrap_or(row);
        let mic = &p.mics[q.mic as usize].path;
        // RELION measures the defocus angle with y down in the image.
        write!(
            s,
            "{:.2} {:.2} {} {:06}@{} {:.1} {:.1} {:.2} 1 {:.3} {}",
            q.x,
            q.y,
            mic,
            i + 1,
            stack_name,
            q.df1,
            q.df2,
            (-q.angle).rem_euclid(180.0),
            q.fom,
            q.class2d + 1
        )?;
        if oriented {
            // The particle centre is at −origin from the box centre.
            write!(
                s,
                " {:.3} {:.3} {:.3} {:.3} {:.3} {}",
                q.euler[0],
                q.euler[1],
                q.euler[2],
                -q.shift[0] as f64 * px,
                -q.shift[1] as f64 * px,
                q.half
            )?;
        }
        writeln!(s)?;
    }
    std::fs::write(out, s)?;
    Ok(())
}

/// Finds the kinds of particle (`discover::run`) and keeps them.
pub fn discover(
    p: &mut Project,
    outline: Option<discover::Outliner>,
    progress: Progress,
) -> Result<discover::Discovery> {
    let cfg = discover::Config {
        dark: p.pick.as_ref().map(|q| q.dark).unwrap_or(true),
        ..Default::default()
    };
    let d = discover::run(p, &cfg, outline, progress)?;
    p.discovery = Some(d.clone());
    p.save()?;
    Ok(d)
}

/// The user's choice of kinds: the particle diameter becomes their size.
pub fn choose(p: &mut Project, kinds: Vec<usize>) -> Result<f64> {
    let d = p.discovery.as_mut().context("还没有寻找颗粒类型")?;
    let chosen: Vec<&discover::Kind> = kinds.iter().filter_map(|&i| d.kinds.get(i)).collect();
    if chosen.is_empty() {
        bail!("请选择至少一种颗粒");
    }
    // Count-weighted median of the chosen sizes.
    let mut v: Vec<(f64, usize)> = chosen.iter().map(|k| (k.diameter_a, k.count)).collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: usize = v.iter().map(|x| x.1).sum();
    let mut acc = 0;
    let mut dia = v[0].0;
    for (x, c) in &v {
        acc += c;
        dia = *x;
        if 2 * acc >= total {
            break;
        }
    }
    d.chosen = kinds;
    // The blob size is about the particle's width; the mask and the box
    // need its longest dimension (side views), so a third more.
    p.diameter_a = (1.3 * dia / 5.0).round() * 5.0;
    p.save()?;
    Ok(p.diameter_a)
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct AutoParams {
    /// Point group; empty: the one the 2D classes suggest.
    pub symmetry: String,
    /// The picks are there already (found from the user's examples and
    /// checked): no picking of its own.
    pub picked: bool,
}

/// Everything after the choice of particle: picking, extraction, 2D
/// classification with the sharp classes kept, the point group, the
/// initial model and the refinement.
pub fn auto(
    p: &mut Project,
    a: &AutoParams,
    outline: Option<discover::Outliner>,
    progress: Progress,
) -> Result<RefineInfo> {
    auto_classes(p, a, outline, progress)?;
    auto_map(p, a, progress)
}

/// The first half of `auto` (the wizard's 2D step): picking unless the
/// picks are there, extraction and 2D classification with the sharp
/// classes chosen. It stops there so the user can look at the classes and
/// change the choice before the 3D half (`auto_map`).
pub fn auto_classes(
    p: &mut Project,
    a: &AutoParams,
    outline: Option<discover::Outliner>,
    progress: Progress,
) -> Result<Class2dInfo> {
    let pick = PickParams {
        diameter_a: p.diameter_a,
        ..p.pick.clone().unwrap_or_default()
    };
    let mut n = if a.picked { p.picks()?.iter().map(Vec::len).sum() } else { pick_all(p, &pick, progress)? };
    if let (Some(f), false) = (outline, a.picked) {
        n = sam_filter(p, f, progress)?;
    }
    if n < 100 {
        bail!("只挑到 {n} 个颗粒，太少了");
    }
    // A box up to 256 when 128 would cap the resolution above 4 Å.
    let (big, _) = extract::boxes(p.diameter_a, p.optics.pixel_a, 128);
    let max_box = if p.optics.pixel_a * big as f64 / 128.0 > 2.0 {
        256
    } else {
        128
    };
    extract_all(p, max_box, true, progress)?;
    class2d(p, &Class2dParams::default(), progress)
}

/// The second half of `auto` (the wizard's 3D step), from the 2D classes
/// as chosen: the point group (from the class averages unless given), the
/// initial model and the gold-standard refinement.
pub fn auto_map(p: &mut Project, a: &AutoParams, progress: Progress) -> Result<RefineInfo> {
    let c = p.class2d.clone().context("还没有二维分类")?;
    let sym = if a.symmetry.trim().is_empty() {
        let (v, dims, _) = data::read_volume(&c.path)?;
        let b = dims[0];
        let avgs: Vec<Vec<f32>> = v.chunks(b * b).map(|x| x.to_vec()).collect();
        let g = discover::symmetry(&avgs, b, p.diameter_a / 2.0 / c.pixel_a, &c.selected);
        p.symmetry = Some(g.clone());
        p.save()?;
        g.symmetry
    } else {
        a.symmetry.trim().to_uppercase()
    };
    // Ab initio in C1 when the point group is a guess (with a wrong or
    // misplaced axis it can settle on a symmetrised mixture); the n-fold
    // axis is then found in the map and put along z, and a Dn tested.
    let guessed = a.symmetry.trim().is_empty();
    let mut m = initial(
        p,
        &InitialParams {
            symmetry: if guessed { "C1".into() } else { sym.clone() },
            ..Default::default()
        },
        progress,
    )?;
    let mut sym = sym;
    if guessed && sym != "C1" {
        let n: usize = sym[1..].parse().unwrap_or(1);
        let (mut v, mut dims, mut px) = data::read_volume(&m.path)?;
        let mut b = dims[0];
        v = discover::centred3(&v, b);
        let mut found = discover::find_axis(&v, b, n);
        // An ab initio run can settle on a poor model (T20S bin 2 with SAM:
        // axis 0.69 although the 2D classes showed a clear 7-fold): two
        // more starts before falling back to C1.
        for seed in [19, 31] {
            if found.is_some() {
                break;
            }
            check_cancel()?;
            eprintln!("ab initio again (seed {seed}): no {n}-fold axis in the model");
            m = initial(
                p,
                &InitialParams {
                    symmetry: "C1".into(),
                    seed,
                    ..Default::default()
                },
                progress,
            )?;
            (v, dims, px) = data::read_volume(&m.path)?;
            b = dims[0];
            v = discover::centred3(&v, b);
            found = discover::find_axis(&v, b, n);
        }
        match found {
            Some((axis, _, _)) => {
                let mut v = discover::align_axis(&v, b, axis);
                sym = format!("C{n}");
                if let Some((phi, dz, c)) = discover::dihedral(&v, b, n) {
                    v = discover::align_dihedral(&v, b, phi, dz);
                    sym = format!("D{n}");
                    if let Some(g) = p.symmetry.as_mut() {
                        g.two_fold = c;
                    }
                }
                data::write_mrc(
                    Path::new(&m.path),
                    &v,
                    dims,
                    px,
                    "TifMrcView Pro: ab initio model (symmetry axis along z)",
                )?;
            }
            None => sym = "C1".into(),
        }
        if let Some(g) = p.symmetry.as_mut() {
            g.symmetry = sym.clone();
        }
        p.save()?;
    }
    // One refinement: a Cn guess is tested for a Dn once the map is
    // refined enough, and refinement goes on in it when there is one.
    let promote = guessed && sym.starts_with('C') && sym != "C1";
    let r = refine(
        p,
        &RefineParams {
            symmetry: sym.clone(),
            promote_dihedral: promote,
            ..Default::default()
        },
        None,
        progress,
    )?;
    if r.params.symmetry != sym {
        if let Some(g) = p.symmetry.as_mut() {
            g.symmetry = r.params.symmetry.clone();
        }
        p.save()?;
    }
    Ok(r)
}

#[cfg(test)]
mod gain_tests {
    use super::looks_like_gain;
    use std::path::Path;

    #[test]
    fn gain_references_are_not_movies() {
        for g in ["norm-amibox05-0.mrc", "20260610_gain.mrc", "CountRef_x.tif", "a.gain"] {
            assert!(looks_like_gain(Path::new(g)), "{g}");
        }
        for m in ["14sep05c_00024sq_00003hl_00002es.frames.tif", "normal_cell_001.mrc", "TS_01.eer"] {
            assert!(!looks_like_gain(Path::new(m)), "{m}");
        }
    }
}
