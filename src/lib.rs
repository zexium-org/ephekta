//! ephekta — rendering, compositing, and effects layer between Zexium
//! and ngpu.
//!
//! Input is "texture + color metadata"; output is the same. Decoding,
//! presentation, and encoding belong to the caller (Zexium).
//! Compositing happens in a linear working space (`Rgba16Float`).
//!
//! Implemented (Phases 0-6): NV12/YUV420P/P010 and RGBA input with
//! BT.601/709/2020 conversion, linear blending, ACES/AgX tone mapping,
//! sRGB/PQ/HLG output and NV12/YUV420P/P010 planar encoder output
//! ([`Frame::finish_planar`]); zero-copy import (see [`import`]);
//! GPU-culled SDF geometry with weighted-blended OIT (see
//! [`geometry`]); post effects including bloom, blur, grading, LUT,
//! depth of field, and motion blur (see [`post::Effect`]); lighting
//! with analytic or ray-query shadows, SVGF denoising, and hybrid
//! GI (see [`lighting`]); TAA and spatial upscale (see
//! [`temporal`]); CV kernels (gray, resize, pyramid,
//! FAST/Harris detection, Lucas-Kanade tracking, warp/remap,
//! spatial filters, morphology, depth processing, TSDF
//! fusion, histogram/CLAHE, Canny, SIFT, integral image,
//! distance transform, connected components) (see [`cv`]).
//! Operations recorded on a [`Frame`] execute in
//! recording order. See [`crate::reference`] for the CPU mirror of
//! the math.
//!
//! # API stability
//!
//! Public enums and the option/description structs are
//! `#[non_exhaustive]`: construct structs through their
//! constructors and `with_*` methods (fields stay public for
//! reading and adjustment), and match enums with a wildcard arm.
//! New variants and fields are then non-breaking additions. The
//! frame's internal pass list is not public API: barriers come
//! from ngpu `declare_uses`, so there is no graph for a caller to
//! inspect or influence; recorded operations simply execute in
//! recording order.
//!
//! Compute pipelines are created lazily on first use, not in
//! [`Ephekta::new`]: a compositing-only caller never compiles the
//! geometry, lighting, or temporal shaders, and a shader failure in
//! an unused phase cannot stop compositing. The price is that
//! shader compilation errors surface from the first
//! [`Frame::finish`] (or [`OutputFrame::read_pixels`]) that needs
//! the pipeline, instead of from construction. Instances on the
//! same device can share one [`PipelineCache`] (see
//! [`Ephekta::pipeline_cache`] and
//! [`Ephekta::with_pipeline_cache`]) so a preview/export pair does
//! not compile the same shaders twice.
//!
//! Every ephekta type holding an ngpu resource carries ngpu's
//! device brand `'d` (for example [`Ephekta`], [`Frame`],
//! [`OutputFrame`]): construct and use them inside
//! `ngpu::api::device::Device::with`, and resources from another
//! device cannot be passed in. Texture and buffer kinds are
//! erased for storage, so caller textures enter as
//! `Texture<'d, AnyTextureKind>` (typed textures convert with
//! `erase_kind()`).
//!
//! [`ngpu`] is re-exported and deliberately tracks ngpu's latest
//! main (no version pin), so ngpu API changes flow through this
//! crate; the re-export exists so callers name the exact ngpu types
//! ephekta was built against.

mod color;
pub mod cv;
mod desc;
mod engine;
mod frame;
mod frame_encode;
mod frame_finish;
mod frame_lighting;
mod frame_ops;
mod frame_post;
pub mod geometry;
mod gpu;
mod graph;
pub mod import;
mod layer;
pub mod lighting;
pub mod mesh;
mod output;
mod pipeline;
pub mod planes;
pub mod post;
pub mod reference;
mod stats;
pub mod temporal;

pub use color::{
    ChromaSiting, ColorMeta, HdrMetadata, MasteringDisplay, Matrix, Output, Primaries, Range,
    ToneMap, Transfer, WorkingSpace,
};
pub use geometry::{Instance, Shape};
pub use import::{ImportedFrame, ImportedTexture};
pub use lighting::{Light, LightingOptions, LitQuad, ShadowMode};
pub use mesh::{Extrusion, Mesh};
/// The ngpu this crate was built against, re-exported so callers
/// name identical types. Tracks ngpu latest main; see crate docs.
pub use ngpu;
pub use ngpu::api::device::SubmissionIndex;
pub use ngpu::api::resource::{
    DmaBufPlane, ExternalFence, ExternalFenceHandle, ExternalHandle, NativeHandle,
};
pub use ngpu::api::video::{Nv12Frame, P010Frame, PlanarVideoFrame, VideoFormat, Yuv420pFrame};
pub use planes::{FAR_DEPTH, MAX_PLANES, Plane, PlaneBuffers, PlaneLighting, Surface};
pub use post::Effect;
pub use temporal::{TaaOptions, UpscaleOptions};

pub use desc::{FrameDesc, PlanarOutputDesc};
pub(crate) use desc::{planar_plane_layout, planar_plane_mode};
pub use engine::Ephekta;
pub(crate) use engine::{SCRATCH_POOL_BUDGET, ScratchBuffer};
pub use frame::Frame;
pub(crate) use frame::{
    FrameOp, chroma_siting_code, layer_dispatch_rect, matrix_code, primaries_code, transfer_code,
};
pub(crate) use layer::LayerRecord;
pub use layer::{Blend, CropRect, LayerSource, Transform};
pub(crate) use output::{
    Finished, validate_output_target, validate_planar_planes, validate_planar_size,
};
pub use output::{OutputFrame, PlanarOutputFrame, TargetFrame};
pub use pipeline::PipelineCache;
pub(crate) use pipeline::PipelineKind;
pub(crate) use stats::SharedTexture;
pub use stats::{DEFAULT_POOL_BUDGET, Error, FrameStats, PoolStats, Result};
#[cfg(test)]
mod lib_tests;
