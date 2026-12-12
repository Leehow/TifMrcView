//! Canonical single-format binary seed handoff (`TMVSEED1`) for STA (`tmv sta --seeds`),
//! `tmv seeds dump`, polar-cone enforcement (`<= 60°`), and post-alignment `FlipAudit`.
//!
//! Guarantees (per Tri-Party Stage 4 `mcp-script-sandbox` & `sta-desktop-selection-ux`):
//! - Single canonical binary format (`seeds.tmvseed`) with explicit `axis_order`,
//!   `handedness`, `origin_a`, `voxel_center_convention`, `polar_cone_deg`, `selection_digest`,
//!   CRC32, and full-payload SHA-256 verification.
//! - Zero silent `MOST_SEEDS = 3000` truncation: explicitly reports `input_seeds` vs `used_seeds`.
//! - Host-derived provenance: producer-supplied `evidence_flags` are recorded strictly as
//!   untrusted producer claims, never as host-trusted verification flags.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::auto::{default_out, live_png, note_json, raw_inputs, resolve_tomogram, result_value, write_used, Emit, Note};
use super::marks::{without_looks, Size};
use super::project::{self as sp, to_raw, Drawn, Source};
use super::Pose;
use crate::artifacts::atomic_write_bytes;

pub const MAGIC: &[u8; 8] = b"TMVSEED1";
pub const VERSION: u16 = 1;
pub const DEFAULT_POLAR_CONE_DEG: f32 = 60.0;

pub const FLAG_ORIENTED: u16 = 1 << 0;
pub const FLAG_USER_DERIVED: u16 = 1 << 1;
pub const FLAG_POLAR_CONE_LOCKED: u16 = 1 << 2;

pub const SEED_FLAG_USER_CONFIRMED: u8 = 1 << 0;
/// Bit 4: pre-locked Gold-Standard half assignment (zero 40-byte ABI break; `04_final_design.md` §3.1).
pub const SEED_FLAG_HALF_LOCKED: u8 = 1 << 4;
/// Bit 5: when `SEED_FLAG_HALF_LOCKED` is set, `0 => Half A`, `1 => Half B`.
pub const SEED_FLAG_HALF_B: u8 = 1 << 5;

/// IEEE 802.3 CRC32 (shared with `sta::pick::journal`).
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AxisOrder {
    Xyz = 0,
}

impl AxisOrder {
    fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::Xyz),
            other => bail!("E_SEED_FORMAT: unsupported axis_order `{other}`"),
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Handedness {
    RightHanded = 0,
    LeftHanded = 1,
}

impl Handedness {
    fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::RightHanded),
            1 => Ok(Self::LeftHanded),
            other => bail!("E_SEED_FORMAT: unsupported handedness `{other}`"),
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoxelConvention {
    /// Voxel index `(i, j, k)` sits at `origin_a + [i, j, k] * voxel_size_a`.
    VoxelCenter0 = 0,
    /// Voxel index `(i, j, k)` sits at `origin_a + [i + 0.5, j + 0.5, k + 0.5] * voxel_size_a`.
    CornerHalf = 1,
}

impl VoxelConvention {
    fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::VoxelCenter0),
            1 => Ok(Self::CornerHalf),
            other => bail!("E_SEED_FORMAT: unsupported voxel_center_convention `{other}`"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SeedHeader {
    pub version: u16,
    pub axis_order: AxisOrder,
    pub handedness: Handedness,
    pub voxel_convention: VoxelConvention,
    pub flags: u16,
    pub polar_cone_deg: f32,
    pub size_a: f32,
    pub selection_digest: [u8; 32],
    /// Producer metadata JSON (script_sha256, snapshot_id, producer claims; never trusted as host verification).
    pub producer: Value,
}

impl Default for SeedHeader {
    fn default() -> Self {
        Self {
            version: VERSION,
            axis_order: AxisOrder::Xyz,
            handedness: Handedness::RightHanded,
            voxel_convention: VoxelConvention::VoxelCenter0,
            flags: FLAG_ORIENTED | FLAG_POLAR_CONE_LOCKED,
            polar_cone_deg: DEFAULT_POLAR_CONE_DEG,
            size_a: 220.0,
            selection_digest: [0u8; 32],
            producer: json!({}),
        }
    }
}

impl SeedHeader {
    pub fn oriented(&self) -> bool {
        (self.flags & FLAG_ORIENTED) != 0
    }
    pub fn user_derived(&self) -> bool {
        (self.flags & FLAG_USER_DERIVED) != 0
    }
    pub fn polar_cone(&self) -> Option<f64> {
        if self.oriented() && self.polar_cone_deg.is_finite() && self.polar_cone_deg > 0.0 {
            Some((self.polar_cone_deg as f64).clamp(1.0, 180.0))
        } else {
            None
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SeedSource {
    pub path: String,
    #[serde(default)]
    pub sha256: String,
    pub dims: [u32; 3],
    pub voxel_size_a: [f32; 3],
    pub origin_a: [f32; 3],
}

/// Fixed 40-byte binary record per seed.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SeedRecord {
    pub source_idx: u32,
    pub unit_id: u32,
    pub patch_id: u32,
    /// Canonical physical coordinates in Å (`origin_a + (vox + half_offset) * voxel_size_a`).
    pub pos_world_a: [f32; 3],
    /// Unit normal vector (Inside -> Outside when oriented).
    pub normal: [f32; 3],
    /// Applied orientation sign (`+1` or `-1`, for audit parity with UI/script).
    pub sign: i8,
    pub flags: u8,
    /// Quantized morphological/confidence score in `0..=10000`.
    pub score_q: u16,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SeedFile {
    pub header: SeedHeader,
    pub sources: Vec<SeedSource>,
    pub seeds: Vec<SeedRecord>,
}

impl SeedFile {
    pub fn encode(&self) -> Result<Vec<u8>> {
        if self.header.version != VERSION {
            bail!("E_SEED_FORMAT: unsupported version {}", self.header.version);
        }
        if self.sources.is_empty() {
            bail!("E_SEED_EMPTY: seed file must declare at least 1 source tomogram");
        }
        for (idx, s) in self.sources.iter().enumerate() {
            if s.voxel_size_a.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                bail!("E_SEED_FORMAT: source {idx} has invalid voxel_size_a {:?}", s.voxel_size_a);
            }
            if s.origin_a.iter().any(|&v| !v.is_finite()) {
                bail!("E_SEED_FORMAT: source {idx} has non-finite origin_a");
            }
        }
        for (i, r) in self.seeds.iter().enumerate() {
            if (r.source_idx as usize) >= self.sources.len() {
                bail!("E_SEED_FORMAT: seed {i} references out-of-range source_idx {}", r.source_idx);
            }
            if r.pos_world_a.iter().any(|v| !v.is_finite()) || r.normal.iter().any(|v| !v.is_finite()) {
                bail!("E_SEED_FORMAT: seed {i} has non-finite position or normal");
            }
            let n2 = r.normal[0] * r.normal[0] + r.normal[1] * r.normal[1] + r.normal[2] * r.normal[2];
            if (n2.sqrt() - 1.0).abs() > 1e-2 {
                bail!("E_SEED_FORMAT: seed {i} normal is not unit length (|n|={:.4})", n2.sqrt());
            }
        }

        let producer_bytes = serde_json::to_vec(&self.header.producer)?;
        let mut buf = Vec::with_capacity(
            128 + producer_bytes.len() + self.sources.len() * 96 + self.seeds.len() * 40 + 36,
        );
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&self.header.version.to_le_bytes());
        buf.push(0u8); // little-endian
        buf.push(self.header.axis_order as u8);
        buf.push(self.header.handedness as u8);
        buf.push(self.header.voxel_convention as u8);
        buf.extend_from_slice(&self.header.flags.to_le_bytes());
        buf.extend_from_slice(&self.header.polar_cone_deg.to_le_bytes());
        buf.extend_from_slice(&self.header.size_a.to_le_bytes());
        buf.extend_from_slice(&(self.sources.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(self.seeds.len() as u32).to_le_bytes());
        buf.extend_from_slice(&self.header.selection_digest);
        buf.extend_from_slice(&(producer_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&producer_bytes);

        for src in &self.sources {
            let pb = src.path.as_bytes();
            let sb = src.sha256.as_bytes();
            buf.extend_from_slice(&(pb.len() as u32).to_le_bytes());
            buf.extend_from_slice(pb);
            buf.extend_from_slice(&(sb.len() as u32).to_le_bytes());
            buf.extend_from_slice(sb);
            for d in src.dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            for v in src.voxel_size_a {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for o in src.origin_a {
                buf.extend_from_slice(&o.to_le_bytes());
            }
        }

        for r in &self.seeds {
            buf.extend_from_slice(&r.source_idx.to_le_bytes());
            buf.extend_from_slice(&r.unit_id.to_le_bytes());
            buf.extend_from_slice(&r.patch_id.to_le_bytes());
            for c in r.pos_world_a {
                buf.extend_from_slice(&c.to_le_bytes());
            }
            for c in r.normal {
                buf.extend_from_slice(&c.to_le_bytes());
            }
            buf.push(r.sign as u8);
            buf.push(r.flags);
            buf.extend_from_slice(&r.score_q.to_le_bytes());
        }

        let crc = crc32_ieee(&buf);
        let sha: [u8; 32] = Sha256::digest(&buf).into();
        buf.extend_from_slice(&crc.to_le_bytes());
        buf.extend_from_slice(&sha);
        Ok(buf)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 8 + 2 + 4 + 2 + 4 + 4 + 4 + 4 + 32 + 4 + 36 {
            bail!("E_SEED_FORMAT: file truncated ({} bytes)", bytes.len());
        }
        let payload_len = bytes.len() - 36;
        let payload = &bytes[..payload_len];
        let want_crc = u32::from_le_bytes(bytes[payload_len..payload_len + 4].try_into().unwrap());
        let got_crc = crc32_ieee(payload);
        if want_crc != got_crc {
            bail!("E_SEED_CORRUPT: CRC32 mismatch (expected {want_crc:#010x}, got {got_crc:#010x})");
        }
        let want_sha = &bytes[payload_len + 4..];
        let got_sha = Sha256::digest(payload);
        if got_sha.as_slice() != want_sha {
            bail!("E_SEED_CORRUPT: SHA-256 payload mismatch");
        }

        let mut cur = 0usize;
        let take = |cur: &mut usize, n: usize| -> Result<&[u8]> {
            if *cur + n > payload.len() {
                bail!("E_SEED_FORMAT: unexpected EOF at byte {}", *cur);
            }
            let s = &payload[*cur..*cur + n];
            *cur += n;
            Ok(s)
        };
        if take(&mut cur, 8)? != MAGIC {
            bail!("E_SEED_FORMAT: invalid magic (expected TMVSEED1)");
        }
        let version = u16::from_le_bytes(take(&mut cur, 2)?.try_into().unwrap());
        if version != VERSION {
            bail!("E_SEED_FORMAT: unsupported version {version} (expected {VERSION})");
        }
        let endian = take(&mut cur, 1)?[0];
        if endian != 0 {
            bail!("E_SEED_FORMAT: unsupported endian flag {endian}");
        }
        let axis_order = AxisOrder::from_u8(take(&mut cur, 1)?[0])?;
        let handedness = Handedness::from_u8(take(&mut cur, 1)?[0])?;
        let voxel_convention = VoxelConvention::from_u8(take(&mut cur, 1)?[0])?;
        let flags = u16::from_le_bytes(take(&mut cur, 2)?.try_into().unwrap());
        let polar_cone_deg = f32::from_le_bytes(take(&mut cur, 4)?.try_into().unwrap());
        let size_a = f32::from_le_bytes(take(&mut cur, 4)?.try_into().unwrap());
        let source_count = u32::from_le_bytes(take(&mut cur, 4)?.try_into().unwrap()) as usize;
        let seed_count = u32::from_le_bytes(take(&mut cur, 4)?.try_into().unwrap()) as usize;
        if source_count > 10_000 || seed_count > 5_000_000 {
            bail!("E_SEED_FORMAT: unreasonable counts (sources={source_count}, seeds={seed_count})");
        }
        let mut selection_digest = [0u8; 32];
        selection_digest.copy_from_slice(take(&mut cur, 32)?);
        let prod_len = u32::from_le_bytes(take(&mut cur, 4)?.try_into().unwrap()) as usize;
        if prod_len > 4 * 1024 * 1024 {
            bail!("E_SEED_FORMAT: producer JSON exceeds 4 MiB");
        }
        let producer: Value = serde_json::from_slice(take(&mut cur, prod_len)?)
            .context("E_SEED_FORMAT: invalid producer JSON")?;

        let mut sources = Vec::with_capacity(source_count);
        for _ in 0..source_count {
            let plen = u32::from_le_bytes(take(&mut cur, 4)?.try_into().unwrap()) as usize;
            let path = std::str::from_utf8(take(&mut cur, plen)?)
                .context("E_SEED_FORMAT: invalid UTF-8 source path")?
                .to_string();
            let slen = u32::from_le_bytes(take(&mut cur, 4)?.try_into().unwrap()) as usize;
            let sha256 = std::str::from_utf8(take(&mut cur, slen)?)
                .context("E_SEED_FORMAT: invalid UTF-8 source sha256")?
                .to_string();
            let mut dims = [0u32; 3];
            for d in &mut dims {
                *d = u32::from_le_bytes(take(&mut cur, 4)?.try_into().unwrap());
            }
            let mut voxel_size_a = [0f32; 3];
            for v in &mut voxel_size_a {
                *v = f32::from_le_bytes(take(&mut cur, 4)?.try_into().unwrap());
            }
            let mut origin_a = [0f32; 3];
            for o in &mut origin_a {
                *o = f32::from_le_bytes(take(&mut cur, 4)?.try_into().unwrap());
            }
            if voxel_size_a.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                bail!("E_SEED_FORMAT: invalid voxel_size_a in source `{path}`");
            }
            sources.push(SeedSource { path, sha256, dims, voxel_size_a, origin_a });
        }

        let mut seeds = Vec::with_capacity(seed_count);
        for i in 0..seed_count {
            let source_idx = u32::from_le_bytes(take(&mut cur, 4)?.try_into().unwrap());
            let unit_id = u32::from_le_bytes(take(&mut cur, 4)?.try_into().unwrap());
            let patch_id = u32::from_le_bytes(take(&mut cur, 4)?.try_into().unwrap());
            let mut pos_world_a = [0f32; 3];
            for c in &mut pos_world_a {
                *c = f32::from_le_bytes(take(&mut cur, 4)?.try_into().unwrap());
            }
            let mut normal = [0f32; 3];
            for c in &mut normal {
                *c = f32::from_le_bytes(take(&mut cur, 4)?.try_into().unwrap());
            }
            let sign = take(&mut cur, 1)?[0] as i8;
            let sflags = take(&mut cur, 1)?[0];
            let score_q = u16::from_le_bytes(take(&mut cur, 2)?.try_into().unwrap());
            if (source_idx as usize) >= sources.len() {
                bail!("E_SEED_FORMAT: seed {i} references invalid source_idx {source_idx}");
            }
            if pos_world_a.iter().any(|v| !v.is_finite()) || normal.iter().any(|v| !v.is_finite()) {
                bail!("E_SEED_FORMAT: seed {i} has non-finite values");
            }
            seeds.push(SeedRecord {
                source_idx,
                unit_id,
                patch_id,
                pos_world_a,
                normal,
                sign,
                flags: sflags,
                score_q,
            });
        }
        if cur != payload.len() {
            bail!("E_SEED_FORMAT: trailing unread bytes ({} != {})", cur, payload.len());
        }

        Ok(Self {
            header: SeedHeader {
                version,
                axis_order,
                handedness,
                voxel_convention,
                flags,
                polar_cone_deg,
                size_a,
                selection_digest,
                producer,
            },
            sources,
            seeds,
        })
    }

    pub fn write(&self, path: &Path) -> Result<String> {
        let bytes = self.encode()?;
        let sha = format!("{:x}", Sha256::digest(&bytes));
        atomic_write_bytes(path, &bytes)?;
        Ok(sha)
    }

    pub fn read(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("failed to read seed file `{}`", path.display()))?;
        Self::decode(&bytes).with_context(|| format!("invalid TMVSEED1 file `{}`", path.display()))
    }

    /// Deterministic human/JSON summary for `tmv seeds dump`.
    pub fn dump_summary(&self, limit: usize) -> Value {
        let mut per_source: BTreeMap<usize, usize> = BTreeMap::new();
        let mut units = std::collections::BTreeSet::new();
        let mut patches = std::collections::BTreeSet::new();
        let mut confirmed = 0usize;
        for r in &self.seeds {
            *per_source.entry(r.source_idx as usize).or_insert(0) += 1;
            units.insert((r.source_idx, r.unit_id));
            patches.insert((r.source_idx, r.patch_id));
            if (r.flags & SEED_FLAG_USER_CONFIRMED) != 0 {
                confirmed += 1;
            }
        }
        let sample: Vec<Value> = self
            .seeds
            .iter()
            .take(limit)
            .map(|r| {
                json!({
                    "sourceIdx": r.source_idx,
                    "unitId": r.unit_id,
                    "patchId": r.patch_id,
                    "posWorldA": r.pos_world_a,
                    "normal": r.normal,
                    "sign": r.sign,
                    "confirmed": (r.flags & SEED_FLAG_USER_CONFIRMED) != 0,
                    "score": r.score_q as f64 / 10000.0,
                })
            })
            .collect();
        let src_rows: Vec<Value> = self
            .sources
            .iter()
            .enumerate()
            .map(|(i, s)| {
                json!({
                    "idx": i,
                    "path": s.path,
                    "sha256": s.sha256,
                    "dims": s.dims,
                    "voxelSizeA": s.voxel_size_a,
                    "originA": s.origin_a,
                    "seedCount": per_source.get(&i).copied().unwrap_or(0),
                })
            })
            .collect();
        json!({
            "ok": true,
            "format": "TMVSEED1",
            "version": self.header.version,
            "axisOrder": self.header.axis_order,
            "handedness": self.header.handedness,
            "voxelConvention": self.header.voxel_convention,
            "oriented": self.header.oriented(),
            "userDerived": self.header.user_derived(),
            "polarConeDeg": self.header.polar_cone(),
            "sizeA": self.header.size_a,
            "selectionDigest": hex_32(&self.header.selection_digest),
            "producer": self.header.producer,
            "sourceCount": self.sources.len(),
            "seedCount": self.seeds.len(),
            "unitCount": units.len(),
            "patchCount": patches.len(),
            "userConfirmedSeeds": confirmed,
            "sources": src_rows,
            "sample": sample,
        })
    }
}

pub fn hex_32(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Post-alignment polar drift audit guaranteeing verified membrane normals were NOT silently flipped 180°.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FlipAudit {
    pub total: usize,
    pub cone_deg: f64,
    pub within_cone_count: usize,
    pub flipped_over_90_count: usize,
    pub flipped_fraction: f64,
    pub max_polar_drift_deg: f64,
    pub median_polar_drift_deg: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
}

impl FlipAudit {
    pub fn compute(orig_axes: &[[f64; 3]], poses: &[Pose], cone_deg: f64) -> Self {
        let n = orig_axes.len().min(poses.len());
        if n == 0 {
            return Self {
                total: 0,
                cone_deg,
                within_cone_count: 0,
                flipped_over_90_count: 0,
                flipped_fraction: 0.0,
                max_polar_drift_deg: 0.0,
                median_polar_drift_deg: 0.0,
                warning: None,
            };
        }
        let mut drifts = Vec::with_capacity(n);
        let mut within = 0usize;
        let mut flipped = 0usize;
        for i in 0..n {
            let a = unit3(orig_axes[i]);
            let r = poses[i].r;
            // Third column of R is where reference +Z points in tomogram coordinates (`shape::frame`).
            let z = unit3([r[0][2], r[1][2], r[2][2]]);
            let cos = (a[0] * z[0] + a[1] * z[1] + a[2] * z[2]).clamp(-1.0, 1.0);
            let deg = cos.acos().to_degrees();
            if deg <= cone_deg + 1e-3 {
                within += 1;
            }
            if deg > 90.0 {
                flipped += 1;
            }
            drifts.push(deg);
        }
        drifts.sort_by(|a, b| a.total_cmp(b));
        let max_deg = *drifts.last().unwrap_or(&0.0);
        let med_deg = drifts[drifts.len() / 2];
        let frac = flipped as f64 / n as f64;
        let warning = if flipped > 0 {
            Some(format!(
                "FLIP_AUDIT_ALERT: {flipped}/{n} particles drifted >90° from verified seed normal (max {max_deg:.1}°)"
            ))
        } else if within < n {
            Some(format!(
                "POLAR_CONE_ALERT: {}/{n} particles drifted beyond {:.1}° cone (max {max_deg:.1}°)",
                n - within,
                cone_deg
            ))
        } else {
            None
        };
        Self {
            total: n,
            cone_deg,
            within_cone_count: within,
            flipped_over_90_count: flipped,
            flipped_fraction: frac,
            max_polar_drift_deg: max_deg,
            median_polar_drift_deg: med_deg,
            warning,
        }
    }
}

fn unit3(v: [f64; 3]) -> [f64; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if n > 1e-12 {
        [v[0] / n, v[1] / n, v[2] / n]
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn same_file(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    if let (Ok(ca), Ok(cb)) = (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        if ca == cb {
            return true;
        }
    }
    Path::new(a).file_name().is_some() && Path::new(a).file_name() == Path::new(b).file_name()
}

pub struct SeedInjection {
    pub drawn: Vec<Drawn>,
    /// Pre-locked gold-standard half per seed (`Some(0|1)` when `SEED_FLAG_HALF_LOCKED` is set).
    pub locked_halves: Vec<Option<u8>>,
    pub input_seeds: usize,
    pub used_seeds: usize,
    pub thinned: bool,
    pub both: bool,
    pub size_a: f64,
    pub polar_cone_deg: Option<f64>,
}

/// Converts a `TMVSEED1` file into `Vec<Drawn>` in raw tomogram voxel coordinates.
/// Never silently truncates at `MOST_SEEDS=3000`: only thins if `max_particles` is explicitly exceeded,
/// and reports both `input_seeds` and `used_seeds`.
pub fn inject_seeds(
    file: &SeedFile,
    inputs: &[String],
    sources: &[Source],
    size_override: Option<Size>,
    max_particles: Option<usize>,
) -> Result<SeedInjection> {
    if file.seeds.is_empty() {
        bail!("E_SEED_EMPTY: seed file contains 0 seeds");
    }
    // Map each seed source index -> (resolved source index, optional Look transform, source spec)
    let mut src_map: Vec<(usize, Option<&crate::tomo::dataset::Look>, &SeedSource)> =
        Vec::with_capacity(file.sources.len());
    for (si, ss) in file.sources.iter().enumerate() {
        let mut matched = None;
        for (i, s) in sources.iter().enumerate() {
            if same_file(&ss.path, &s.path)
                || inputs.get(i).is_some_and(|inp| same_file(&ss.path, inp) && s.look.as_ref().is_none_or(|l| !same_file(&ss.path, &l.path)))
            {
                matched = Some((i, None));
                break;
            }
            if let Some(look) = s.look.as_ref().filter(|l| same_file(&ss.path, &l.path)) {
                matched = Some((i, Some(look)));
                break;
            }
        }
        // Single-tomogram fallback when caller explicitly supplied 1 matching tomogram
        if matched.is_none() && file.sources.len() == 1 && sources.len() == 1 {
            matched = Some((0, None));
        }
        let Some((idx, look)) = matched else {
            bail!(
                "E_SEED_SOURCE_MISMATCH: seed source[{si}] `{}` is not among the supplied tomograms",
                ss.path
            );
        };
        src_map.push((idx, look, ss));
    }

    let half_off = match file.header.voxel_convention {
        VoxelConvention::VoxelCenter0 => 0.0,
        VoxelConvention::CornerHalf => 0.5,
    };

    let mut drawn = Vec::with_capacity(file.seeds.len());
    let mut locked_halves = Vec::with_capacity(file.seeds.len());
    for r in &file.seeds {
        let (target_idx, look, ss) = src_map[r.source_idx as usize];
        let vox = [
            ((r.pos_world_a[0] as f64 - ss.origin_a[0] as f64) / ss.voxel_size_a[0] as f64) - half_off,
            ((r.pos_world_a[1] as f64 - ss.origin_a[1] as f64) / ss.voxel_size_a[1] as f64) - half_off,
            ((r.pos_world_a[2] as f64 - ss.origin_a[2] as f64) / ss.voxel_size_a[2] as f64) - half_off,
        ];
        let pos = match look {
            Some(l) => to_raw(vox, 1, 1, l),
            None => vox,
        };
        let mut axis = unit3([r.normal[0] as f64, r.normal[1] as f64, r.normal[2] as f64]);
        if file.header.handedness == Handedness::LeftHanded {
            // Convert LeftHanded -> canonical RightHanded tomogram frame by reflecting Z normal component
            // only if caller explicitly flagged LeftHanded.
            axis[2] = -axis[2];
        }
        drawn.push(Drawn { source: target_idx, pos, axis });
        let lh = if (r.flags & SEED_FLAG_HALF_LOCKED) != 0 {
            Some(if (r.flags & SEED_FLAG_HALF_B) != 0 { 1u8 } else { 0u8 })
        } else {
            None
        };
        locked_halves.push(lh);
    }

    let input_seeds = drawn.len();
    let mut thinned = false;
    if let Some(cap) = max_particles {
        if drawn.len() > cap && cap >= 20 {
            let n = drawn.len();
            let idxs: Vec<usize> = (0..cap).map(|k| k * n / cap).collect();
            drawn = idxs.iter().map(|&j| drawn[j].clone()).collect();
            locked_halves = idxs.iter().map(|&j| locked_halves[j]).collect();
            thinned = true;
        }
    }
    let used_seeds = drawn.len();
    let size_a = match size_override {
        Some(s) => s.angstrom(),
        None if file.header.size_a.is_finite() && file.header.size_a >= 40.0 => {
            file.header.size_a as f64
        }
        None => 220.0,
    };
    let both = !file.header.oriented();
    let polar_cone_deg = file.header.polar_cone();

    Ok(SeedInjection {
        drawn,
        locked_halves,
        input_seeds,
        used_seeds,
        thinned,
        both,
        size_a,
        polar_cone_deg,
    })
}

/// Primary STA execution path for `TMVSEED1` (`tmv sta --seeds <path>.tmvseed`).
#[allow(clippy::too_many_arguments)]
pub fn run_seeds(
    inputs: &[String],
    seed_path: &Path,
    size: Option<&str>,
    polar_cone_override: Option<f64>,
    max_particles: Option<usize>,
    out: Option<&str>,
    emit: Emit,
    b64: &(dyn Fn(&[u8]) -> String + Sync),
) -> Result<Value> {
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    let seed_file = SeedFile::read(seed_path)?;
    let raw_in = if inputs.is_empty() {
        let from_file: Vec<String> = seed_file.sources.iter().map(|s| s.path.clone()).collect();
        raw_inputs(&from_file)?
    } else {
        raw_inputs(inputs)?
    };
    let Some(first) = raw_in.first() else {
        bail!("请先选择断层图或提供有效的种子文件");
    };
    let out_dir = match out.filter(|o| !o.is_empty()) {
        Some(o) => PathBuf::from(o),
        None => default_out(first),
    };
    let note = |n: Note| emit("sta-note", note_json(&n));
    let sources: Vec<Source> = raw_in.iter().map(|i| resolve_tomogram(i, &note).source()).collect();
    let (raw_in, sources) = without_looks(&raw_in, sources);

    let size_override = size.map(|s| Size::parse(Some(s)));
    let inj = inject_seeds(&seed_file, &raw_in, &sources, size_override, max_particles)?;
    let polar_cone = polar_cone_override.or(inj.polar_cone_deg);

    let before = Instant::now().checked_sub(Duration::from_secs(1)).unwrap_or_else(Instant::now);
    let last = Mutex::new((before, before));
    let due = |slot: usize, gap: u64| {
        let mut l = last.lock().unwrap();
        let t = if slot == 0 { &mut l.0 } else { &mut l.1 };
        let ok = t.elapsed() >= Duration::from_millis(gap);
        if ok {
            *t = Instant::now();
        }
        ok
    };
    let progress = |label: &str, done: usize, total: usize| {
        if done >= total || due(0, 100) {
            emit("sta-progress", json!({ "label": label, "done": done, "total": total }));
        }
    };
    let live = |vol: &[f32]| {
        if due(1, 350) {
            if let Some(png) = live_png(vol, 120) {
                emit("sta-live", json!({ "png": b64(&png) }));
            }
        }
    };

    let dir = out_dir.join("seeds");
    std::fs::create_dir_all(&dir)?;
    let has_locked = inj.locked_halves.iter().all(|h| h.is_some());
    let (report, flip_audit) = if inj.both && polar_cone.is_none() {
        // Unoriented globular particles (e.g. multi-scale `tmv pick run` ribosome/complex seeds):
        // full GPU 3D SO(3) de novo initial model + Pass::Fine 64³ refinement + raw-tilt bin1 reconstruction
        // with strict `TMVSEED1` locked-half Gold-Standard independence!
        let rep = sp::run_unoriented_seeds(
            &sources,
            &inj.drawn,
            has_locked.then_some(inj.locked_halves.as_slice()),
            inj.size_a,
            &dir.to_string_lossy(),
            &progress,
            &live,
        )?;
        (rep, None)
    } else {
        sp::run_drawn_with_cone_and_halves(
            &sources,
            &inj.drawn,
            inj.both,
            inj.size_a,
            polar_cone,
            has_locked.then_some(inj.locked_halves.as_slice()),
            &dir.to_string_lossy(),
            &progress,
            &live,
        )?
    };

    if let Some(audit) = &flip_audit {
        let _ = crate::artifacts::atomic_write_json(&dir.join("flip_audit.json"), audit, true);
    }

    let used_meta = json!({
        "kind": "seeds",
        "format": "TMVSEED1",
        "seedFile": seed_path.to_string_lossy(),
        "selectionDigest": hex_32(&seed_file.header.selection_digest),
        "inputSeeds": inj.input_seeds,
        "usedSeeds": inj.used_seeds,
        "thinned": inj.thinned,
        "oriented": !inj.both,
        "polarConeDeg": polar_cone,
        "sizeA": inj.size_a.round(),
        "flipAudit": flip_audit,
    });
    write_used(&dir, &super::auto::with_tilt(used_meta, sources.iter().map(|s| s.path.as_str())));

    Ok(json!({
        "needsChoice": false,
        "report": serde_json::to_value(&report)?,
        "result": result_value(&dir, b64)?,
        "out": dir,
        "seeds": true,
        "inputSeeds": inj.input_seeds,
        "usedSeeds": inj.used_seeds,
        "thinned": inj.thinned,
        "polarConeDeg": polar_cone,
        "selectionDigest": hex_32(&seed_file.header.selection_digest),
        "flipAudit": flip_audit,
        "sizeA": inj.size_a,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_seed_file(n_seeds: usize) -> SeedFile {
        let mut seeds = Vec::with_capacity(n_seeds);
        for i in 0..n_seeds {
            let theta = i as f32 * 0.25;
            let nx = theta.cos();
            let ny = theta.sin();
            seeds.push(SeedRecord {
                source_idx: 0,
                unit_id: (i / 50) as u32 + 1,
                patch_id: (i / 10) as u32 + 1,
                pos_world_a: [100.0 + i as f32, 200.0, 300.0],
                normal: [nx, ny, 0.0],
                sign: 1,
                flags: SEED_FLAG_USER_CONFIRMED,
                score_q: 8500,
            });
        }
        SeedFile {
            header: SeedHeader {
                selection_digest: [0xAB; 32],
                producer: json!({ "tool": "test", "scriptSha256": "deadbeef" }),
                ..Default::default()
            },
            sources: vec![SeedSource {
                path: "/tmp/test_tomo.mrc".into(),
                sha256: "00".repeat(32),
                dims: [256, 256, 128],
                voxel_size_a: [10.0, 10.0, 10.0],
                origin_a: [0.0, 0.0, 0.0],
            }],
            seeds,
        }
    }

    #[test]
    fn tmvseed1_roundtrip_and_corruption_detection() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("test.tmvseed");
        let sf = sample_seed_file(120);
        let sha = sf.write(&path).unwrap();
        assert_eq!(sha.len(), 64);

        let back = SeedFile::read(&path).unwrap();
        assert_eq!(back, sf);

        let dump = back.dump_summary(5);
        assert_eq!(dump["format"], "TMVSEED1");
        assert_eq!(dump["seedCount"], 120);
        assert_eq!(dump["sample"].as_array().unwrap().len(), 5);

        // Flip 1 bit in payload -> CRC32 must catch it!
        let mut bad = std::fs::read(&path).unwrap();
        bad[40] ^= 0x01;
        let err = SeedFile::decode(&bad).unwrap_err().to_string();
        assert!(err.contains("E_SEED_CORRUPT"), "got: {err}");
    }

    #[test]
    fn no_silent_3000_seed_truncation() {
        let sf = sample_seed_file(4200);
        let sources = vec![Source {
            path: "/tmp/test_tomo.mrc".into(),
            tilts: [-60.0, 60.0],
            look: None,
            series: None,
        }];
        let inputs = vec!["/tmp/test_tomo.mrc".to_string()];
        let inj = inject_seeds(&sf, &inputs, &sources, None, None).unwrap();
        assert_eq!(inj.input_seeds, 4200);
        assert_eq!(inj.used_seeds, 4200);
        assert!(!inj.thinned);
        assert!(!inj.both);
        assert_eq!(inj.polar_cone_deg, Some(60.0));
    }

    #[test]
    fn asymmetric_membrane_phantom_end_to_end_zero_flips() {
        use crate::tomo::output::write_mrc;

        // Create a 64^3 synthetic tomogram with a spherical membrane shell (r=22 vox, apix=10 Å)
        // where density is DARK (negative, cryo-EM convention) on the membrane and has a strong
        // distinct asymmetric ectodomain knob strictly on the OUTWARD (+normal) side at r = 25.5 vox.
        let n = 64usize;
        let apix = 10.0f32;
        let center = [32.0f64, 32.0, 32.0];
        let radius = 21.0f64;
        let mut vol = vec![0.0f32; n * n * n];
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let dx = x as f64 - center[0];
                    let dy = y as f64 - center[1];
                    let dz = z as f64 - center[2];
                    let r = (dx * dx + dy * dy + dz * dz).sqrt();
                    // Membrane bilayer dark band at r = 21.0
                    let mem = -2.0 * (-(r - radius).powi(2) / (2.0 * 1.1 * 1.1)).exp();
                    // Asymmetric ectodomain (stronger dark band strictly OUTSIDE at r = 24.5)
                    let ecto = -3.0 * (-(r - (radius + 3.5)).powi(2) / (2.0 * 1.0 * 1.0)).exp();
                    // Faint positive lumen background inside (r < 19)
                    let lum = if r < radius - 2.0 { 0.4 } else { 0.0 };
                    vol[(z * n + y) * n + x] = (mem + ecto + lum) as f32;
                }
            }
        }
        let tmp = tempfile::tempdir().unwrap();
        let mrc_path = tmp.path().join("asym_membrane.mrc");
        write_mrc(&mrc_path.to_string_lossy(), &vol, [n, n, n], apix as f64, false).unwrap();

        // Sample 36 outward-oriented seeds on the sphere using Fibonacci spiral.
        let mut records = Vec::new();
        let golden = std::f64::consts::PI * (3.0 - 5.0f64.sqrt());
        for k in 0..36 {
            let y = 1.0 - (k as f64 / 35.0) * 2.0;
            let r_xz = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden * k as f64;
            let nrm = [theta.cos() * r_xz, y, theta.sin() * r_xz];
            let pos_vox = [
                center[0] + radius * nrm[0],
                center[1] + radius * nrm[1],
                center[2] + radius * nrm[2],
            ];
            records.push(SeedRecord {
                source_idx: 0,
                unit_id: 1,
                patch_id: (k as u32) + 1,
                pos_world_a: [
                    (pos_vox[0] * apix as f64) as f32,
                    (pos_vox[1] * apix as f64) as f32,
                    (pos_vox[2] * apix as f64) as f32,
                ],
                normal: [nrm[0] as f32, nrm[1] as f32, nrm[2] as f32],
                sign: 1,
                flags: SEED_FLAG_USER_CONFIRMED,
                score_q: 9500,
            });
        }
        let sf = SeedFile {
            header: SeedHeader {
                polar_cone_deg: 45.0,
                size_a: 140.0,
                ..Default::default()
            },
            sources: vec![SeedSource {
                path: mrc_path.to_string_lossy().into_owned(),
                sha256: String::new(),
                dims: [n as u32; 3],
                voxel_size_a: [apix; 3],
                origin_a: [0.0; 3],
            }],
            seeds: records,
        };
        let seed_path = tmp.path().join("phantom.tmvseed");
        sf.write(&seed_path).unwrap();

        let out_dir = tmp.path().join("sta_out");
        let res = run_seeds(
            &[mrc_path.to_string_lossy().into_owned()],
            &seed_path,
            Some("140A"),
            Some(45.0),
            None,
            Some(&out_dir.to_string_lossy()),
            &|_, _| {},
            &|_| String::new(),
        )
        .unwrap();

        let audit: FlipAudit = serde_json::from_value(res["flipAudit"].clone()).unwrap();
        assert_eq!(audit.flipped_over_90_count, 0, "flip audit detected flipped particles: {audit:?}");
        assert!(audit.max_polar_drift_deg <= 45.5, "polar drift exceeded cone: {audit:?}");
        assert_eq!(res["inputSeeds"], 36);
        assert_eq!(res["usedSeeds"], 36);

        // Verify the final average map has the dark ectodomain strictly on the +Z side (z > mid)
        // vs the brighter lumen on the -Z side (z < mid)!
        let avg_path = res["report"]["map"].as_str().unwrap();
        let (avg_data, [aw, ah, az], _) = crate::tomo::pipeline::load(avg_path).unwrap();
        let mut plus_z_min = f32::MAX;
        let mut minus_z_min = f32::MAX;
        let mid = az / 2;
        let cx = aw / 2;
        let cy = ah / 2;
        for z in 0..az {
            let v = avg_data[(z * ah + cy) * aw + cx];
            if z > mid + 1 && z < az - 2 {
                plus_z_min = plus_z_min.min(v);
            } else if z > 1 && z + 1 < mid {
                minus_z_min = minus_z_min.min(v);
            }
        }
        assert!(
            plus_z_min < minus_z_min,
            "expected asymmetric ectodomain (darker/more negative) on +Z side (plus_z_min={plus_z_min:.3}, minus_z_min={minus_z_min:.3})"
        );
    }

    #[test]
    fn tmvseed1_locked_halves_and_corner_half_roundtrip_into_inject_seeds() {
        let tmp = tempfile::tempdir().unwrap();
        let mrc = tmp.path().join("raw.mrc");
        let apix = 5.0f32;
        let sf = SeedFile {
            header: SeedHeader {
                voxel_convention: VoxelConvention::CornerHalf,
                size_a: 260.0,
                ..Default::default()
            },
            sources: vec![SeedSource {
                path: mrc.to_string_lossy().into_owned(),
                sha256: String::new(),
                dims: [64, 64, 32],
                voxel_size_a: [apix; 3],
                origin_a: [10.0, 20.0, 30.0],
            }],
            seeds: vec![
                SeedRecord {
                    source_idx: 0,
                    unit_id: 1,
                    patch_id: 1,
                    pos_world_a: [10.0 + (12.0 + 0.5) * apix, 20.0 + (15.0 + 0.5) * apix, 30.0 + (8.0 + 0.5) * apix],
                    normal: [0.0, 0.0, 1.0],
                    sign: 1,
                    flags: SEED_FLAG_USER_CONFIRMED | SEED_FLAG_HALF_LOCKED,
                    score_q: 8000,
                },
                SeedRecord {
                    source_idx: 0,
                    unit_id: 2,
                    patch_id: 2,
                    pos_world_a: [10.0 + (40.0 + 0.5) * apix, 20.0 + (44.0 + 0.5) * apix, 30.0 + (16.0 + 0.5) * apix],
                    normal: [0.0, 0.0, 1.0],
                    sign: 1,
                    flags: SEED_FLAG_USER_CONFIRMED | SEED_FLAG_HALF_LOCKED | SEED_FLAG_HALF_B,
                    score_q: 8500,
                },
                SeedRecord {
                    source_idx: 0,
                    unit_id: 3,
                    patch_id: 3,
                    pos_world_a: [10.0 + (20.0 + 0.5) * apix, 20.0 + (22.0 + 0.5) * apix, 30.0 + (12.0 + 0.5) * apix],
                    normal: [0.0, 0.0, 1.0],
                    sign: 1,
                    flags: SEED_FLAG_USER_CONFIRMED,
                    score_q: 7000,
                },
            ],
        };
        let p = tmp.path().join("locked.tmvseed");
        sf.write(&p).unwrap();
        let read_back = SeedFile::read(&p).unwrap();
        let src = Source {
            path: mrc.to_string_lossy().into_owned(),
            tilts: [-60.0, 60.0],
            look: None,
            series: None,
        };
        let inj = inject_seeds(&read_back, &[src.path.clone()], &[src], None, None).unwrap();
        assert_eq!(inj.locked_halves, vec![Some(0), Some(1), None]);
        assert!((inj.drawn[0].pos[0] - 12.0).abs() < 1e-4);
        assert!((inj.drawn[0].pos[1] - 15.0).abs() < 1e-4);
        assert!((inj.drawn[0].pos[2] - 8.0).abs() < 1e-4);
        assert!((inj.drawn[1].pos[0] - 40.0).abs() < 1e-4);
        assert!((inj.drawn[1].pos[1] - 44.0).abs() < 1e-4);
        assert!((inj.drawn[1].pos[2] - 16.0).abs() < 1e-4);
    }
}
