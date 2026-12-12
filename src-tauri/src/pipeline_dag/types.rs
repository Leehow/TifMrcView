//! Strongly-typed runtime values flowing between nodes in `tmv_pipeline`.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use serde_json::Value;

use crate::artifacts::{pid_temp_path, VolumeFrame};
use crate::autoseg::bridge::{
    DetectedTrack, EvidenceLineage, FilamentGraph, ParentCoverageInterval,
};
use crate::autoseg::lumen::{AnchorRegion, TrackSelection, TrackTable};
use crate::autoseg::objects::{ObjTable, ObjectMap, SurfelSet};
use crate::contract::PortType;

/// Runtime value stored in a pipeline node's output slot.
/// Supports transparent spill-to-disk for large `f32` buffers when host memory is tight.
#[derive(Clone, Debug)]
pub enum SlotValue {
    Volume { data: F32Buf, frame: VolumeFrame },
    ScoreField { data: F32Buf, frame: VolumeFrame },
    LogOdds { data: F32Buf, frame: VolumeFrame },
    EdgeCost { data: F32Buf, frame: VolumeFrame },
    Labels { data: Vec<u16>, frame: VolumeFrame },
    Mask { data: Vec<bool>, frame: VolumeFrame },
    VerifyField {
        data: F32Buf,
        excl: Vec<bool>,
        frame: VolumeFrame,
        source_sha256: Option<String>,
        lineage: EvidenceLineage,
    },
    AxisFieldU8 {
        data: Vec<u8>,
        frame: VolumeFrame,
    },
    TrackSet {
        tracks: Vec<DetectedTrack>,
        coarse_trunks: Vec<DetectedTrack>,
        parent_coverage: Vec<ParentCoverageInterval>,
        dims: [usize; 3],
        apix_a: [f32; 3],
        origin_a: [f32; 3],
        lineage: EvidenceLineage,
        source_sha256: Option<String>,
    },
    FilamentGraph(Arc<FilamentGraph>),
    AnchorRegion(Arc<AnchorRegion>),
    TrackTable(Arc<TrackTable>),
    TrackSelection(Arc<TrackSelection>),
    ObjectMap(Arc<ObjectMap>),
    ObjTable(Arc<ObjTable>),
    SurfelSet(Arc<SurfelSet>),
    Json(Value),
    Png {
        bytes: Vec<u8>,
        width: u32,
        height: u32,
        saved_path: Option<String>,
        metrics: Value,
    },
}

#[derive(Clone, Debug)]
pub enum F32Buf {
    Ram(Vec<f32>),
    Spilled { path: PathBuf, len: usize },
}

impl F32Buf {
    pub fn len(&self) -> usize {
        match self {
            Self::Ram(v) => v.len(),
            Self::Spilled { len, .. } => *len,
        }
    }

    pub fn resident_bytes(&self) -> u64 {
        match self {
            Self::Ram(v) => (v.len() * std::mem::size_of::<f32>()) as u64,
            Self::Spilled { .. } => 0,
        }
    }

    pub fn to_vec(&self) -> Result<Vec<f32>> {
        match self {
            Self::Ram(v) => Ok(v.clone()),
            Self::Spilled { path, len } => {
                let raw = fs::read(path)
                    .with_context(|| format!("failed to reload spilled buffer `{}`", path.display()))?;
                let mut out = Vec::with_capacity(*len);
                for chunk in raw.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                Ok(out)
            }
        }
    }

    pub fn spill_to_dir(&mut self, scratch_dir: &std::path::Path, tag: &str) -> Result<u64> {
        let Self::Ram(v) = self else {
            return Ok(0);
        };
        let bytes_freed = (v.len() * 4) as u64;
        fs::create_dir_all(scratch_dir)?;
        let path = pid_temp_path(&scratch_dir.join(format!("{tag}.f32bin")));
        let mut raw = Vec::with_capacity(v.len() * 4);
        for &x in v.iter() {
            raw.extend_from_slice(&x.to_le_bytes());
        }
        fs::write(&path, &raw)?;
        let len = v.len();
        *self = Self::Spilled { path, len };
        Ok(bytes_freed)
    }

    pub fn cleanup_spill(&self) {
        if let Self::Spilled { path, .. } = self {
            let _ = fs::remove_file(path);
        }
    }
}

impl SlotValue {
    pub fn port_type(&self) -> PortType {
        match self {
            Self::Volume { .. } => PortType::VolumeF32,
            Self::ScoreField { .. } => PortType::ScoreFieldF32,
            Self::LogOdds { .. } => PortType::LogOddsF32,
            Self::EdgeCost { .. } => PortType::EdgeCostF32,
            Self::Labels { .. } => PortType::LabelsU16,
            Self::Mask { .. } => PortType::MaskBool,
            Self::VerifyField { .. } => PortType::VerifyField,
            Self::AxisFieldU8 { .. } => PortType::AxisFieldU8,
            Self::TrackSet { .. } => PortType::TrackSet,
            Self::FilamentGraph(_) => PortType::FilamentGraph,
            Self::AnchorRegion(_) => PortType::AnchorRegion,
            Self::TrackTable(_) => PortType::TrackTable,
            Self::TrackSelection(_) => PortType::TrackSelection,
            Self::ObjectMap(_) => PortType::ObjectMap,
            Self::ObjTable(_) => PortType::ObjTable,
            Self::SurfelSet(_) => PortType::SurfelSet,
            Self::Json(_) => PortType::JsonValue,
            Self::Png { .. } => PortType::PngImage,
        }
    }

    pub fn resident_bytes(&self) -> u64 {
        match self {
            Self::Volume { data, .. }
            | Self::ScoreField { data, .. }
            | Self::LogOdds { data, .. }
            | Self::EdgeCost { data, .. } => data.resident_bytes(),
            Self::VerifyField { data, excl, .. } => data.resident_bytes() + excl.len() as u64,
            Self::AxisFieldU8 { data, .. } => data.len() as u64,
            Self::Labels { data, .. } => (data.len() * 2) as u64,
            Self::Mask { data, .. } => data.len() as u64,
            Self::AnchorRegion(r) => {
                r.state_2bit.len() as u64
                    + r.coarse_conf
                        .as_ref()
                        .map(|(v, _, _)| (v.len() * 4) as u64)
                        .unwrap_or(0)
            }
            Self::TrackSet { tracks, .. } => (tracks.len() * 256) as u64,
            Self::FilamentGraph(g) => ((g.tracks.len() + g.bridges.len()) * 256) as u64,
            Self::TrackTable(t) => (t.rows.len() * 96) as u64,
            Self::TrackSelection(s) => (s.selected_ids.len() * 32) as u64,
            Self::ObjectMap(o) => o.resident_bytes(),
            Self::ObjTable(t) => t.resident_bytes(),
            Self::SurfelSet(s) => s.resident_bytes(),
            Self::Json(_) => 1024,
            Self::Png { bytes, .. } => bytes.len() as u64,
        }
    }

    pub fn spill_if_large(&mut self, scratch_dir: &std::path::Path, tag: &str) -> Result<u64> {
        match self {
            Self::Volume { data, .. }
            | Self::ScoreField { data, .. }
            | Self::LogOdds { data, .. }
            | Self::EdgeCost { data, .. }
            | Self::VerifyField { data, .. } => data.spill_to_dir(scratch_dir, tag),
            _ => Ok(0),
        }
    }

    pub fn cleanup(&self) {
        match self {
            Self::Volume { data, .. }
            | Self::ScoreField { data, .. }
            | Self::LogOdds { data, .. }
            | Self::EdgeCost { data, .. }
            | Self::VerifyField { data, .. } => data.cleanup_spill(),
            _ => {}
        }
    }
}
