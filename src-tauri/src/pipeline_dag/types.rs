//! Strongly-typed runtime values flowing between nodes in `tmv_pipeline`.

use std::fs;
use std::path::PathBuf;

use anyhow::{Context, Result};
use serde_json::Value;

use crate::artifacts::{pid_temp_path, VolumeFrame};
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
            Self::Labels { data, .. } => (data.len() * 2) as u64,
            Self::Mask { data, .. } => data.len() as u64,
            Self::Json(_) => 1024,
            Self::Png { bytes, .. } => bytes.len() as u64,
        }
    }

    pub fn spill_if_large(&mut self, scratch_dir: &std::path::Path, tag: &str) -> Result<u64> {
        match self {
            Self::Volume { data, .. }
            | Self::ScoreField { data, .. }
            | Self::LogOdds { data, .. }
            | Self::EdgeCost { data, .. } => data.spill_to_dir(scratch_dir, tag),
            _ => Ok(0),
        }
    }

    pub fn cleanup(&self) {
        match self {
            Self::Volume { data, .. }
            | Self::ScoreField { data, .. }
            | Self::LogOdds { data, .. }
            | Self::EdgeCost { data, .. } => data.cleanup_spill(),
            _ => {}
        }
    }
}
