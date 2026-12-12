//! Evidence map lineage, polarity, and transfer-function accounting (`EvidenceMap` vs `ProposalMap`).
//!
//! Strictly separates linear measured evidence (raw WBP, true independent half-maps, STA averages,
//! or explicitly tagged `PostprocessedSpa`) from dewedged/denoised proposal/display maps.

use serde::{Deserialize, Serialize};

use super::frame::GridFrame;

/// Scientific lineage of a density map; prevents dewedged or subtracted maps from silently
/// masquerading as independent linear evidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MapLineage {
    LinearRawWbp,
    TrueHalfPair,
    StaAverage,
    PostprocessedSpa,
    DewedgedProposalOnly,
    DerivedSubtracted,
    Unknown,
}

impl MapLineage {
    pub fn allows_certification(self) -> bool {
        matches!(self, Self::LinearRawWbp | Self::TrueHalfPair | Self::StaAverage | Self::PostprocessedSpa)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::LinearRawWbp => "linear_raw_wbp",
            Self::TrueHalfPair => "true_half_pair",
            Self::StaAverage => "sta_average",
            Self::PostprocessedSpa => "postprocessed_spa",
            Self::DewedgedProposalOnly => "dewedged_proposal_only",
            Self::DerivedSubtracted => "derived_subtracted",
            Self::Unknown => "unknown",
        }
    }
}

/// Contrast polarity convention (`-1.0` = dark biological density as in Cryo-ET; `+1.0` = bright density).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Polarity {
    Dark,
    Bright,
    Auto,
}

impl Polarity {
    pub fn sign(self) -> f64 {
        match self {
            Self::Dark => -1.0,
            Self::Bright => 1.0,
            Self::Auto => -1.0,
        }
    }
}

/// Effective missing-wedge & resolution transfer parameters for the scored volume.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TransferModel {
    /// Tilt bounds in degrees (`[-60, 60]` default for single-axis cryo-ET; `[-90, 90]` for SPA).
    pub tilts_deg: [f64; 2],
    /// In-plane tilt axis rotation angle (degrees, 0 = Y axis).
    pub tilt_axis_deg: f64,
    /// True when tilt range was assumed rather than read from acquisition metadata.
    pub tilt_assumed: bool,
    /// Effective local resolution in Ångströms.
    pub resolution_a: f64,
    /// True when resolution was conservatively estimated (`max(4*apix, ...)`) without half-map FSC.
    pub resolution_assumed: bool,
    /// Contrast sign actually applied (`-1.0` dark, `+1.0` bright).
    pub polarity_sign: f64,
    pub polarity_source: String,
}

impl TransferModel {
    /// Fraction of the 3D Fourier sphere measured by the single-axis tilt range.
    pub fn measured_fourier_fraction(&self) -> f64 {
        let span = (self.tilts_deg[1] - self.tilts_deg[0]).abs().clamp(10.0, 180.0);
        (span / 180.0).clamp(0.15, 1.0)
    }

    /// Continuous observability (`0..=1`) of a plane normal `n` under the tilt wedge,
    /// generalized for arbitrary in-plane tilt axis angle `tilt_axis_deg`!
    pub fn surface_normal_visibility(&self, n: [f64; 3]) -> f64 {
        let span = (self.tilts_deg[1] - self.tilts_deg[0]).abs();
        if span >= 179.5 {
            return 1.0;
        }
        // Rotate normal into canonical Y-tilt-axis frame by -tilt_axis_deg about Z
        let rad = -self.tilt_axis_deg.to_radians();
        let (c, s) = (rad.cos(), rad.sin());
        let nx = c * n[0] - s * n[1];
        let ny = s * n[0] + c * n[1];
        let nz = n[2];
        crate::sta::flat::shows([nx, ny, nz], self.tilts_deg[0], self.tilts_deg[1])
    }

    /// Applies the 3D missing-wedge mask (in world coordinates with arbitrary tilt axis) to a
    /// cubic power-of-two template box `n^3` and returns `(wedged_cube, wedge_visibility)`.
    ///
    /// Computes `wedgeVisibility = Σ|W · F(T)|² / Σ|F(T)|²` (continuous in `[0, 1]`),
    /// eliminating directional Z-elongation bias by normalizing every orientation by its
    /// observable Fourier power!
    pub fn apply_wedge_to_cube(&self, cube: &[f32], n: usize) -> (Vec<f32>, f64) {
        let span = (self.tilts_deg[1] - self.tilts_deg[0]).abs();
        if span >= 179.5 || !n.is_power_of_two() || cube.len() != n * n * n {
            return (cube.to_vec(), 1.0);
        }
        // Build rotated tilt frame: columns are [x_tilt, y_tilt_axis, z_beam]
        let rad = self.tilt_axis_deg.to_radians();
        let (c, s) = (rad.cos(), rad.sin());
        let frame = [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let wmask = build_arbitrary_axis_wedge(n, &frame, self.tilts_deg[0], self.tilts_deg[1]);
        let (mut re, mut im) = crate::spa::fourier::ft3(n, cube);
        let mut p_all = 0.0f64;
        let mut p_obs = 0.0f64;
        for i in 1..re.len() {
            let p = (re[i] as f64) * (re[i] as f64) + (im[i] as f64) * (im[i] as f64);
            p_all += p;
            let w = wmask[i];
            re[i] *= w;
            im[i] *= w;
            if w > 0.0 {
                p_obs += p * (w as f64) * (w as f64);
            }
        }
        let vis = if p_all > 1e-18 { (p_obs / p_all).clamp(0.0, 1.0) } else { 1.0 };
        let out = crate::spa::fourier::ift3(n, &re, &im);
        (out, vis)
    }
}

/// Builds a 3D missing-wedge binary mask on an unshifted `n^3` Fourier grid for an arbitrary
/// orthonormal acquisition frame `[x_perp, y_tilt_axis, z_beam]`.
pub fn build_arbitrary_axis_wedge(n: usize, frame: &[[f64; 3]; 3], lo: f64, hi: f64) -> Vec<f32> {
    let (lo, hi) = (lo.min(hi) - 1e-6, lo.max(hi) + 1e-6);
    let mut out = vec![0.0f32; n * n * n];
    for z in 0..n {
        let kz = crate::spa::fourier::freq(z, n) as f64;
        for y in 0..n {
            let ky = crate::spa::fourier::freq(y, n) as f64;
            let row = (z * n + y) * n;
            for x in 0..n {
                let kx = crate::spa::fourier::freq(x, n) as f64;
                // Project k onto acquisition x_perp (col 0) and z_beam (col 2)
                let a_raw = frame[0][0] * kx + frame[1][0] * ky + frame[2][0] * kz;
                let b_raw = frame[0][2] * kx + frame[1][2] * ky + frame[2][2] * kz;
                let (mut a, mut b) = (a_raw, b_raw);
                if a < 0.0 || (a == 0.0 && b < 0.0) {
                    a = -a;
                    b = -b;
                }
                let angle = if a == 0.0 && b == 0.0 { 0.0 } else { b.atan2(a).to_degrees() };
                out[row + x] = if (lo..=hi).contains(&angle) { 1.0 } else { 0.0 };
            }
        }
    }
    out
}

/// Infers default map lineage, polarity, tilt bounds, and conservative resolution from volume metadata.
pub fn infer_evidence_defaults(
    path: &str,
    frame: &GridFrame,
    vol: &[f32],
    polarity_req: Polarity,
    tilts_override: Option<[f64; 2]>,
    tilt_axis_deg: f64,
    resolution_override: Option<f64>,
    lineage_override: Option<MapLineage>,
) -> (MapLineage, TransferModel) {
    let apix = frame.mean_apix_a();
    let lower = path.to_ascii_lowercase();
    let looks_dewedged = lower.contains("wedge")
        || lower.contains("dewedge")
        || lower.contains("wiener")
        || lower.contains("isonet")
        || lower.contains("icosym");
    let looks_spa = frame.dims[0] == frame.dims[1]
        && frame.dims[1] == frame.dims[2]
        && apix < 4.5
        && (lower.contains("refine") || lower.contains("spa") || lower.contains("sta") || lower.contains("sharp"));

    let lineage = lineage_override.unwrap_or_else(|| {
        if looks_spa {
            if lower.contains("sharp") {
                MapLineage::PostprocessedSpa
            } else {
                MapLineage::StaAverage
            }
        } else if looks_dewedged {
            MapLineage::DewedgedProposalOnly
        } else {
            MapLineage::LinearRawWbp
        }
    });

    let (tilts_deg, tilt_assumed) = match tilts_override {
        Some(t) => ([t[0].min(t[1]), t[0].max(t[1])], false),
        None if matches!(lineage, MapLineage::StaAverage | MapLineage::PostprocessedSpa) => ([-90.0, 90.0], true),
        None => ([-60.0, 60.0], true),
    };

    let (resolution_a, resolution_assumed) = match resolution_override.filter(|r| r.is_finite() && *r > 0.0) {
        Some(r) => (r.max(2.0 * apix), false),
        None => {
            let est = if matches!(lineage, MapLineage::StaAverage | MapLineage::PostprocessedSpa) {
                (3.0 * apix).max(4.0)
            } else {
                (4.0 * apix).max(15.0)
            };
            (est, true)
        }
    };

    let (polarity_sign, polarity_source) = match polarity_req {
        Polarity::Dark => (-1.0, "user_dark".to_string()),
        Polarity::Bright => (1.0, "user_bright".to_string()),
        Polarity::Auto => {
            if matches!(lineage, MapLineage::StaAverage | MapLineage::PostprocessedSpa) {
                // Verify skewness for bright SPA/STA maps
                let (mean, skew) = sample_mean_skew(vol);
                if skew >= -0.05 || mean.abs() < 1e-9 {
                    (1.0, "auto_spa_bright".to_string())
                } else {
                    (-1.0, "auto_skew_dark".to_string())
                }
            } else {
                (-1.0, "auto_tomo_dark".to_string())
            }
        }
    };

    let transfer = TransferModel {
        tilts_deg,
        tilt_axis_deg,
        tilt_assumed,
        resolution_a,
        resolution_assumed,
        polarity_sign,
        polarity_source,
    };
    (lineage, transfer)
}

fn sample_mean_skew(vol: &[f32]) -> (f64, f64) {
    let step = (vol.len() / 65536).max(1);
    let mut n = 0.0f64;
    let mut sum = 0.0f64;
    for &v in vol.iter().step_by(step) {
        if v.is_finite() {
            sum += v as f64;
            n += 1.0;
        }
    }
    if n < 8.0 {
        return (0.0, 0.0);
    }
    let mean = sum / n;
    let (mut m2, mut m3) = (0.0f64, 0.0f64);
    for &v in vol.iter().step_by(step) {
        if v.is_finite() {
            let d = v as f64 - mean;
            m2 += d * d;
            m3 += d * d * d;
        }
    }
    let var = (m2 / n).max(1e-18);
    let skew = (m3 / n) / var.powf(1.5);
    (mean, skew)
}
