#[cfg(all(feature = "desktop", target_os = "android"))]
mod android;
#[cfg(feature = "desktop")]
mod assoc;
pub mod align;
pub mod ctf;
pub mod denoise;
mod denoise_nad;
mod nad_eed;
#[cfg(feature = "pro")]
mod nad_eed_gpu;
#[cfg(feature = "pro")]
pub mod model_store;
#[cfg(feature = "pro")]
pub mod trained_models;
pub mod diffraction;
#[cfg(feature = "pro")]
pub mod ctf_gpu;
#[cfg(feature = "pro")]
pub mod denoise_gpu;
#[cfg(feature = "pro")]
pub mod denoise_learn;
#[cfg(feature = "pro")]
pub mod denoise_m1;
#[cfg(feature = "pro")]
pub mod denoise_sym;
#[cfg(feature = "pro")]
pub mod denoise_icosym;
pub mod edition;
#[cfg_attr(not(all(feature = "desktop", feature = "pro")), allow(dead_code))]
mod documents;
#[cfg_attr(not(all(feature = "desktop", feature = "pro")), allow(dead_code))]
mod merge_export;
#[cfg_attr(not(all(feature = "desktop", feature = "pro")), allow(dead_code))]
mod merge_project;
pub mod fft;
pub mod formats;
pub mod imod;
pub mod color_zone;
pub mod density_grid;
pub mod figure_render;
pub mod figure_spec;
pub mod fitmap;
pub mod geom3;
pub mod iso_pipeline;
pub mod isosurface;
pub mod labels;
pub mod label_import;
pub mod mesh_components;
pub mod mesh_export;
pub mod mesh_wire;
pub mod pdb_mesh;
pub mod surfaces;
#[cfg(feature = "pro")]
pub mod classify;
#[cfg(feature = "pro")]
pub mod unet;
#[cfg(feature = "pro")]
pub mod bigbuf;
#[cfg(feature = "pro")]
pub mod conv_grad;
#[cfg(feature = "pro")]
pub mod wedge;
#[cfg(feature = "pro")]
pub mod wedge_pyramid;
#[cfg(feature = "pro")]
pub mod wedge_d1;
#[cfg(feature = "pro")]
pub mod autoseg;
#[cfg(feature = "pro")]
pub mod membrane;
#[cfg(feature = "pro")]
pub mod filaments;
#[cfg(feature = "pro")]
pub mod live;
pub mod image;
pub mod ortho;
#[cfg_attr(not(feature = "desktop"), allow(dead_code))]
mod open_requests;
#[cfg(feature = "desktop")]
mod mem;
#[cfg(feature = "desktop")]
pub(crate) mod fetch;
#[cfg(all(test, feature = "desktop"))]
mod ipc_config_tests;
pub mod plugins;
#[cfg_attr(not(feature = "desktop"), allow(dead_code))]
mod plugin_assoc;
pub mod render;
pub mod relocate;
pub mod reslice;
pub mod spectro;
pub mod particles;
pub mod stem4d;
pub mod spectrum;
pub mod volume;
pub mod xray_data;
#[cfg(all(feature = "desktop", not(target_os = "android")))]
mod update;
#[cfg(all(feature = "desktop", target_os = "android"))]
#[path = "update_android.rs"]
mod update;
#[cfg(any(feature = "desktop", feature = "pro"))]
pub mod sam;
#[cfg(any(feature = "desktop", feature = "pro"))]
pub mod segpick;
#[cfg(any(feature = "desktop", feature = "pro"))]
pub mod structure;
pub mod thumb;

#[cfg(feature = "desktop")]
include!("desktop.rs");
#[cfg(all(feature = "desktop", feature = "pro"))]
include!("desktop_documents.rs");

#[cfg(feature = "pro")]
pub mod project_dirs;

#[cfg(feature = "pro")]
pub mod tomo;

#[cfg(feature = "pro")]
pub mod motion;

#[cfg(feature = "pro")]
pub mod spa;

/// Subtomogram averaging (Pro).
#[cfg(feature = "pro")]
pub mod sta;

/// Automated Cryo-EM / Cryo-ET molecular docking & in-situ back-mapping (Pro).
#[cfg(feature = "pro")]
pub mod dock;

/// The headless command-line tool `tmv` (Pro processing on servers).
#[cfg(feature = "pro")]
pub mod cli;

/// Artifact safety, write confinement, `.tmv-meta.json` provenance & unified memory accounting.
pub mod artifacts;

/// Pure-Rust visual QC sheets, Conical Z-FSC, and shared engine diagnostics.
#[cfg(feature = "pro")]
pub mod qc;

/// Single-source 3-tier MCP contract (profiles, closed schemas, errors, L3 ops, docs).
#[cfg(feature = "pro")]
pub mod contract;

/// Isolated background job supervisor & detached CLI/DAG worker runtime.
#[cfg(feature = "pro")]
pub mod jobs;

/// Strongly-typed L3 operator & zero-I/O DAG execution engine.
#[cfg(feature = "pro")]
pub mod pipeline_dag;

/// Sandboxed `TMS-1` static SSA physical-unit recipe compiler & transactional runner.
#[cfg(feature = "pro")]
pub mod script;

/// Model Context Protocol (MCP) JSON-RPC 2.0 stdio server (`tmv mcp`).
#[cfg(feature = "pro")]
pub mod mcp;

#[cfg(feature = "pro")]
pub mod remote_agent;

#[cfg(feature = "pro")]
pub mod acquisition;

#[cfg(feature = "pro")]
pub mod compute;

#[cfg(feature="pro")]
pub mod resources;

#[cfg(feature="pro")]
pub mod gpu_workers;

#[cfg(feature="pro")]
pub mod multi_gpu;
