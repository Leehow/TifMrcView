//! Pure-Rust scientific quality control: visual inspection sheets (`view`),
//! radial & directional Conical Z-FSC (`fsc`), and shared diagnostic flags (`diagnose`).

pub mod diagnose;
pub mod fsc;
pub mod view;

pub use diagnose::{
    adapt_flags_for_profile, diagnose_autoseg, diagnose_denoise, diagnose_inspect, diagnose_tomo,
    diagnose_view, Flag, NextAction, Severity, Verdict,
};
pub use fsc::{compute_fsc_3d, FscKind, FscReport};
pub use view::{render_view_sheet, ViewMetrics, ViewPreset, ViewRequest, ViewResult};
