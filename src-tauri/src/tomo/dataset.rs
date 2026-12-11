//! A tilt series and what the Cryo-ET steps made of it, kept in
//! `<stem>.tomo.json` (in `2_tomograms/` of the project, beside the stack
//! for an old flat project) so the steps hand their results on
//! (and a session can be resumed): the even/odd half stacks from motion
//! correction, angles, optics, the alignment, per-tilt CTF and the
//! tomograms. Paths are stored as given (absolute).

use super::{geometry, Alignment};
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const VERSION: u32 = 1;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Optics {
    pub kv: f64,
    pub cs_mm: f64,
    pub amplitude: f64,
    /// Pixel size of the stack, Å (None: unknown).
    pub pixel_a: Option<f64>,
}

impl Default for Optics {
    fn default() -> Self {
        Optics { kv: 300.0, cs_mm: 2.7, amplitude: 0.07, pixel_a: None }
    }
}

/// CTF of one tilt at the tilt axis (the image centre).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TiltCtf {
    /// Section of the stack.
    pub z: usize,
    pub df1: f64,
    pub df2: f64,
    /// Direction of df1 in the stack's image, degrees.
    pub angle: f64,
    pub fit_res: f64,
    pub score: f64,
    /// The fit failed (no usable rings, typical at high tilt): the defocus
    /// is taken from the neighbouring tilts instead.
    #[serde(default)]
    pub estimated: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Ctf {
    pub tilts: Vec<TiltCtf>,
    /// +1 or −1: whether defocus grows (+1) or shrinks across the axis
    /// toward +x of the aligned view for positive tilts; 0 when unknown.
    pub gradient: i8,
    /// Paired z-score confidence of the gradient sign determination.
    #[serde(default)]
    pub gradient_confidence: f64,
    /// Optional specimen pretilt across the tilt axis inferred from CTF defocus plane (°).
    #[serde(default)]
    pub pretilt_x: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Tomogram {
    pub path: String,
    /// "full", "even", "odd", "denoised", "wedge".
    pub kind: String,
    pub bin: usize,
    pub thickness: usize,
    pub method: String,
    #[serde(default)]
    pub phase_flipped: bool,
    /// For a full tomogram: its even and odd half tomograms, same geometry.
    #[serde(default)]
    pub halves: Option<[String; 2]>,
    /// For a full tomogram made for subtomogram averaging: the clear
    /// (denoised) companion to look at and pick on, and how its voxels map
    /// onto this one's.
    #[serde(default)]
    pub look: Option<Look>,
    /// Where the tomogram's middle section lies from the tilt axis, in its
    /// sections (`recon::Params::z_offset`); None for one made with a slope
    /// along Y or before this was kept. With it a point of the tomogram can
    /// be found again in the tilt images (`sta::tilt`).
    #[serde(default)]
    pub z_offset: Option<f64>,
    /// For one made with a slope along Y: its depth offset and slope
    /// (`recon::Params::z_offset`, `y_slope`), so its views can still be
    /// projected again (the check of the wedge filling) though a point of
    /// it is not mapped back for subtomogram averaging.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sloped: Option<[f64; 2]>,
    /// For a tomogram whose missing wedge was filled: how far to trust it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trust: Option<WedgeTrust>,
    /// Optional path to the `tmv.pyramid/1` companion manifest emitted alongside OctaWedge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pyramid_manifest: Option<String>,
    /// For derived volumes (`denoised`, `wedge`, `deconvolved`): explicit path
    /// of the parent raw (`full`) reconstruction this volume was produced from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw: Option<String>,
}

/// How far a wedge-filled tomogram can be trusted, measured on tilt views
/// kept back from it (`pipeline::wedge`, `wedge::Check`): during the first
/// part of the training the highest tilts at both ends were left out of
/// the half tomograms; the network's results were projected along them and
/// compared with the views themselves by Fourier ring correlation, each
/// half's result against the other half's views (`quality::score_halves`).
/// The network scored is part trained and fills a wedge a few degrees wider
/// than the final one, so the numbers are a lower bound for the result.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct WedgeTrust {
    /// The check was run (else `reason` says why not).
    pub checked: bool,
    pub reason: Option<String>,
    /// The filled result agrees with the views kept back better than the
    /// reconstruction it started from, by more than two standard errors.
    pub passed: bool,
    /// Tilts (°) of the views kept back.
    pub held_tilts: Vec<f64>,
    /// Mean over those views of the FRC at 0.05–0.25 cycles/pixel
    /// (`quality::HELD_WIDE`) and its standard error: the filled result.
    pub frc: f64,
    pub frc_se: f64,
    /// The same for the half tomograms as reconstructed, and what they
    /// were reconstructed with ("SART", "WBP").
    pub base_frc: f64,
    pub base_frc_se: f64,
    pub base: String,
    /// Mean of the differences view by view, and its standard error.
    pub gain: f64,
    pub gain_se: f64,
    /// Per view kept back: the filled result's FRC and the reconstruction's.
    pub per_view: Vec<[f64; 2]>,
    /// The same score on views that were used: what the network kept of
    /// the measured signal, and the reconstruction's.
    pub used_frc: f64,
    pub used_base_frc: f64,
    /// FRC at 0.02–0.05 cycles/pixel of the result as the network gave it
    /// and with its lowest frequencies taken from the data
    /// (`wedge::restore_low`), and which of the two the tomogram got.
    pub low_frc: f64,
    pub low_frc_restored: f64,
    pub restored_low: bool,
    /// Training steps done when the check was made, of how many.
    pub steps: [usize; 2],
    /// The check by place (`wedge::trust_map`, design §5.2): an MRC of
    /// one value per box, the correlation of the network's guess with
    /// components the other half measured that its input lacked. Box k
    /// along an axis covers voxels `map_offset + k·map_side` onward.
    pub confidence_map: Option<String>,
    pub map_side: usize,
    pub map_offset: [usize; 3],
    /// Median of the map over boxes the training cubes did not cover, and
    /// over those they did (which may score high from training alone).
    pub map_corr: Option<f64>,
    pub map_corr_seen: Option<f64>,
    /// The line shown to the user.
    pub line: String,
}

/// A companion tomogram of the same specimen, sampled twice as coarsely and
/// denoised, to look at and find particles on. A voxel index (x, y, z) of the
/// computing tomogram is `scale × look index + offset`, per axis; indices are
/// voxel centres, so a voxel's centre is its integer index.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Look {
    pub path: String,
    pub scale: f64,
    pub offset: [f64; 3],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Dataset {
    pub version: u32,
    /// The tilt series (sections in any order; `angles` per section).
    pub stack: String,
    /// Half stacks from the even and odd frames of each movie, same layout.
    #[serde(default)]
    pub even: Option<String>,
    #[serde(default)]
    pub odd: Option<String>,
    pub angles: Vec<f64>,
    /// Cumulative pre-exposure dose per stack section (e⁻/Å²), empty when unknown.
    #[serde(default)]
    pub pre_exposure: Vec<f64>,
    /// Axis angle from the acquisition metadata, our convention (see geometry).
    #[serde(default)]
    pub axis_hint: Option<f64>,
    #[serde(default)]
    pub optics: Optics,
    #[serde(default)]
    pub alignment: Option<Alignment>,
    #[serde(default)]
    pub ctf: Option<Ctf>,
    #[serde(default)]
    pub tomograms: Vec<Tomogram>,
    /// What each view shows on its own and whether the program would use
    /// it (`triage`); empty until the views were looked at.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub checks: Vec<super::triage::ViewCheck>,
    /// The user's own choice per section: true keeps a view the program
    /// would leave out, false drops one. Never changed by the program.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub picks: std::collections::BTreeMap<usize, bool>,
    /// What the program makes of the series as a whole.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<super::triage::Verdict>,
    /// The user's choice for the whole series (None: the program's verdict).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub take: Option<bool>,
    /// The aligned views at a small size, to look at how well they align.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aligned: Option<String>,
    /// The tomogram to look at that the one-click reconstruction made last
    /// for each purpose ("survey", "display", "sta").
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub made: std::collections::BTreeMap<String, String>,
    /// What was done after the reconstruction of each of `made` (the steps
    /// ticked in 「三维重构」, in words).
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub made_steps: std::collections::BTreeMap<String, Vec<String>>,
    /// The views left out of the alignment after 精对齐 last went over it:
    /// it is not repeated while they stay the same.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fine_aligned: Option<Vec<usize>>,
    /// Per-section exposure dose (e⁻/Å²) from acquisition metadata (`.mdoc`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub doses: Vec<Option<f64>>,
    /// Per-section cumulative pre-exposure (`PriorRecordDose` in `.mdoc`), e⁻/Å².
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prior_doses: Vec<Option<f64>>,
    /// Partner tilt-series stack (`*b.st` / `*a.st`) when part of a dual-axis pair.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dual_partner: Option<String>,
    /// Fitted 3D affine registration (`Axis B → Axis A`) from dual-axis combination.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dual_registration: Option<super::dual::DualRegistration>,
}

/// Where the dataset of a stack is kept: `2_tomograms/<stem>.tomo.json` of
/// its project, or beside the stack for a project made with the old flat
/// layout (see `project_dirs`).
pub fn path_for(stack: &str) -> PathBuf {
    crate::project_dirs::dataset_path(stack)
}

impl Dataset {
    /// The dataset saved for the stack (`path_for`), or a new one from its metadata.
    pub fn open(stack: &str, sections: usize, pixel_a: Option<f64>) -> Result<Dataset> {
        let file = path_for(stack);
        if file.exists() {
            let mut d: Dataset = serde_json::from_slice(&std::fs::read(&file)?)?;
            // The project folder was moved (processed elsewhere and copied
            // here): what lies under the old project folder is now under this one.
            if d.stack != stack {
                let was = d.stack.clone();
                d = crate::relocate::relocate_dirs(d, crate::project_dirs::root_str(&was), crate::project_dirs::root_str(stack));
                d.stack = stack.into();
            }
            if d.version <= VERSION && d.angles.len() == sections {
                if d.dual_partner.is_none() {
                    if let Some(pair) = super::dual::detect_pair(Path::new(stack)) {
                        let p = if pair.axis_a == Path::new(stack) { pair.axis_b } else { pair.axis_a };
                        d.dual_partner = Some(p.to_string_lossy().into_owned());
                    }
                }
                if d.pre_exposure.is_empty() {
                    if let Ok(meta) = geometry::metadata(stack, sections) {
                        if meta.pre_exposures.len() == sections
                            && meta.pre_exposures.iter().all(|v| v.is_some())
                        {
                            d.pre_exposure = meta.pre_exposures.into_iter().map(Option::unwrap).collect();
                        }
                    }
                }
                return Ok(d);
            }
            eprintln!("tomo: {} does not match the stack, starting over", file.display());
        }
        let meta = geometry::metadata(stack, sections).unwrap_or_default();
        let dual_partner = super::dual::detect_pair(Path::new(stack)).map(|pair| {
            let p = if pair.axis_a == Path::new(stack) { pair.axis_b } else { pair.axis_a };
            p.to_string_lossy().into_owned()
        });
        let pre_exposure = if meta.pre_exposures.len() == sections
            && meta.pre_exposures.iter().all(|v| v.is_some())
        {
            meta.pre_exposures.into_iter().map(Option::unwrap).collect()
        } else {
            Vec::new()
        };
        Ok(Dataset {
            version: VERSION,
            stack: stack.into(),
            even: sibling(stack, "even"),
            odd: sibling(stack, "odd"),
            angles: meta.angles,
            pre_exposure,
            axis_hint: meta.axis,
            optics: Optics {
                pixel_a: pixel_a.or(meta.pixel_a),
                kv: meta.kv.unwrap_or_else(|| Optics::default().kv),
                ..Default::default()
            },
            alignment: None,
            ctf: None,
            tomograms: Vec::new(),
            checks: Vec::new(),
            picks: Default::default(),
            verdict: None,
            take: None,
            aligned: None,
            made: Default::default(),
            made_steps: Default::default(),
            fine_aligned: None,
            doses: meta.doses,
            prior_doses: meta.prior_doses,
            dual_partner,
            dual_registration: None,
        })
    }

    /// Cumulative mid-exposure dose (e⁻/Å²) per section of `self.stack`,
    /// falling back to `.mdoc` metadata for datasets saved before doses were kept.
    pub fn cumulative_doses(&self) -> Vec<Option<f64>> {
        if !self.prior_doses.is_empty() || !self.doses.is_empty() {
            return geometry::cumulative_doses(&self.angles, &self.doses, &self.prior_doses);
        }
        if let Ok(meta) = geometry::metadata(&self.stack, self.angles.len()) {
            return geometry::cumulative_doses(&self.angles, &meta.doses, &meta.prior_doses);
        }
        vec![None; self.angles.len()]
    }

    pub fn save(&self) -> Result<()> {
        if self.angles.is_empty() {
            bail!("还没有倾转角，无法保存数据集");
        }
        let file = path_for(&self.stack);
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let part = file.with_extension("json.part");
        std::fs::write(&part, serde_json::to_vec_pretty(self)?)?;
        std::fs::rename(&part, &file)?;
        Ok(())
    }

    /// Replaces any tomogram at the same path, else adds it.
    pub fn add_tomogram(&mut self, t: Tomogram) {
        self.tomograms.retain(|o| o.path != t.path);
        self.tomograms.push(t);
    }
}

/// `x_even.mrc` beside `x.mrc`, if it exists (motion correction writes them).
fn sibling(stack: &str, half: &str) -> Option<String> {
    let p = Path::new(stack);
    let f = p.with_file_name(format!("{}_{half}.{}", p.file_stem()?.to_str()?, p.extension()?.to_str()?));
    f.exists().then(|| f.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(p: &Path) -> String {
        p.to_string_lossy().into_owned()
    }

    fn started(stack: &str) -> Dataset {
        let mut d = Dataset::open(stack, 3, Some(2.0)).unwrap();
        d.angles = vec![-30.0, 0.0, 30.0];
        d
    }

    fn copy_all(from: &Path, to: &Path) {
        std::fs::create_dir_all(to).unwrap();
        for e in std::fs::read_dir(from).unwrap().flatten() {
            let (f, t) = (e.path(), to.join(e.file_name()));
            if f.is_dir() {
                copy_all(&f, &t);
            } else {
                std::fs::copy(&f, &t).unwrap();
            }
        }
    }

    #[test]
    fn a_new_project_keeps_its_dataset_in_the_tomograms_folder_and_survives_a_copy() {
        let up = tempfile::tempdir().unwrap();
        let old = up.path().join("disk1/proj");
        std::fs::create_dir_all(&old).unwrap();
        let stack = s(&old.join("ts.mrc"));
        let mut d = started(&stack);
        d.add_tomogram(Tomogram { path: s(&old.join("2_tomograms/ts_wbp.mrc")), kind: "full".into(), bin: 4, thickness: 10, method: "wbp".into(), phase_flipped: false, halves: None, look: Some(Look { path: s(&old.join("3_clean/ts_look.mrc")), scale: 2.0, offset: [0.0; 3] }), z_offset: None, sloped: None, trust: None, pyramid_manifest: None, raw: None });
        d.save().unwrap();
        assert_eq!(path_for(&stack), old.join("2_tomograms/ts.tomo.json"));
        assert!(old.join("2_tomograms/ts.tomo.json").is_file());
        assert!(!old.join("ts.tomo.json").exists(), "nothing beside the raw stack");
        assert_eq!(Dataset::open(&stack, 3, None).unwrap().tomograms.len(), 1);
        // The whole project folder copied to another disk: the recorded paths are re-rooted.
        let new = up.path().join("disk2/proj");
        copy_all(&old, &new);
        let moved = Dataset::open(&s(&new.join("ts.mrc")), 3, None).unwrap();
        assert_eq!(moved.stack, s(&new.join("ts.mrc")));
        assert_eq!(moved.tomograms[0].path, s(&new.join("2_tomograms/ts_wbp.mrc")));
        assert_eq!(moved.tomograms[0].look.as_ref().unwrap().path, s(&new.join("3_clean/ts_look.mrc")));
    }

    #[test]
    fn a_stack_made_from_frames_lies_in_the_motion_folder_and_the_whole_project_moves_with_it() {
        let up = tempfile::tempdir().unwrap();
        let old = up.path().join("a/frames");
        std::fs::create_dir_all(old.join("1_motion")).unwrap();
        let stack = s(&old.join("1_motion/ts.mrc"));
        let mut d = started(&stack);
        d.even = Some(s(&old.join("1_motion/ts_even.mrc")));
        d.add_tomogram(Tomogram { path: s(&old.join("2_tomograms/ts_wbp.mrc")), kind: "full".into(), bin: 4, thickness: 10, method: "wbp".into(), phase_flipped: false, halves: None, look: None, z_offset: None, sloped: None, trust: None, pyramid_manifest: None, raw: None });
        d.save().unwrap();
        assert!(old.join("2_tomograms/ts.tomo.json").is_file());
        assert!(!old.join("1_motion/ts.tomo.json").exists());
        let new = up.path().join("b/frames");
        copy_all(&old, &new);
        let moved = Dataset::open(&s(&new.join("1_motion/ts.mrc")), 3, None).unwrap();
        assert_eq!(moved.even.as_deref(), Some(s(&new.join("1_motion/ts_even.mrc")).as_str()));
        assert_eq!(moved.tomograms[0].path, s(&new.join("2_tomograms/ts_wbp.mrc")));
    }

    #[test]
    fn an_old_flat_project_keeps_its_dataset_beside_the_stack() {
        let up = tempfile::tempdir().unwrap();
        let dir = up.path().join("flat");
        std::fs::create_dir_all(&dir).unwrap();
        let stack = s(&dir.join("ts.mrc"));
        // Made by an earlier version: the json lies beside the stack.
        let old = serde_json::json!({ "version": 1, "stack": stack, "angles": [-30.0, 0.0, 30.0], "tomograms": [{ "path": s(&dir.join("ts_wbp.mrc")), "kind": "full", "bin": 4, "thickness": 10, "method": "wbp" }] });
        std::fs::write(dir.join("ts.tomo.json"), old.to_string()).unwrap();
        let mut d = Dataset::open(&stack, 3, None).unwrap();
        assert_eq!(d.tomograms.len(), 1);
        d.optics.kv = 200.0;
        d.save().unwrap();
        assert_eq!(path_for(&stack), dir.join("ts.tomo.json"));
        assert_eq!(Dataset::open(&stack, 3, None).unwrap().optics.kv, 200.0);
        let mut names: Vec<String> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        assert_eq!(names, ["ts.tomo.json"], "no step folder appears and nothing moves");
    }
}
