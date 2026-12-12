//! Compatibility enum retained only for legacy CLI/UI `--sam` flag parsing.
//! Per TmvSeg v2 architecture lock, 2D natural-image SAM 2.1/3.1 has been removed
//! from 3D automatic segmentation in favor of native 3D physics-scale Random Forest
//! (`autoseg::features3d` + `classify::Classifier3d`) and custom-op `TmvSegNetM`.

use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum SamPolicy {
    Auto,
    Sam21,
    Sam31,
    Hybrid,
    Off,
}
