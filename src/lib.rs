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
//! [`temporal`]). Operations recorded on a [`Frame`] execute in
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
//! [`ngpu`] is re-exported and deliberately tracks ngpu's latest
//! main (no version pin), so ngpu API changes flow through this
//! crate; the re-export exists so callers name the exact ngpu types
//! ephekta was built against.

mod color;
pub mod geometry;
mod graph;
pub mod import;
pub mod lighting;
pub mod post;
pub mod reference;
pub mod temporal;

pub use color::{
    ChromaSiting, ColorMeta, HdrMetadata, MasteringDisplay, Matrix, Output, Primaries, Range,
    ToneMap, Transfer, WorkingSpace,
};
pub use geometry::{Instance, Shape};
use graph::{Graph, Pass};
pub use import::{ImportedFrame, ImportedTexture};
pub use lighting::{Light, LightingOptions, LitQuad, ShadowMode};
/// The ngpu this crate was built against, re-exported so callers
/// name identical types. Tracks ngpu latest main; see crate docs.
pub use ngpu;
pub use ngpu::api::video::{PlanarVideoFrame, VideoFormat};
pub use ngpu::api::{
    DmaBufPlane, ExternalFence, ExternalFenceHandle, ExternalHandle, NativeHandle, SubmissionIndex,
};
pub use post::Effect;
pub use temporal::{TaaOptions, UpscaleOptions};

use std::cell::RefCell;
use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use ngpu::api::{
    Access, Buffer, BufferDesc, BufferFlags, BufferKind, ComputePipeline, ComputePipelineDesc,
    Device, Maintain, NgpuError, PooledTexture, Queue, ResourceAccess, ResourceUse, ShaderDesc,
    Texture, TextureDesc, TextureFlags, TextureFormat, TextureKind, TexturePool,
};

/// Default intermediate texture pool budget: sixteen 4K `Rgba16Float` frames.
///
/// The budget caps checked-out plus retained intermediate textures
/// (see [`Ephekta::with_pool_budget`] for the exhaustion behavior).
pub const DEFAULT_POOL_BUDGET: u64 = 1 << 30;

/// A pooled intermediate texture under shared ownership. Temporal
/// history retains the very texture a frame returns as its working
/// image (ping-pong by ownership, no history copy pass); the frame
/// copy-on-writes before any later in-place operation would mutate
/// the retained history. See `Frame::ensure_unique_working`.
type SharedTexture = Arc<PooledTexture>;

/// What one finished frame cost to encode.
///
/// Returned by [`OutputFrame::stats`], [`TargetFrame::stats`], and
/// [`PlanarOutputFrame::stats`]; every `finish*` variant reports
/// the frame it submitted. Counts are structural
/// (passes/dispatches/allocations), not GPU timings: they change
/// when the encoding changes, on any adapter, so a CI assertion on
/// them catches pass-count regressions that wall-clock numbers on
/// software adapters cannot. Also useful for sizing pools.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct FrameStats {
    /// Operations recorded on the frame (layers, instances,
    /// effects, lighting, TAA, upscale), excluding the clear and
    /// the output conversion.
    pub recorded_ops: usize,
    /// Compute passes encoded, including the clear and the output
    /// conversion (one per plane for planar output).
    pub passes: usize,
    /// `dispatch_workgroups` calls encoded.
    pub dispatches: usize,
    /// Total workgroups across all dispatches.
    pub workgroups: u64,
    /// Intermediate textures checked out of the pool while encoding
    /// (working, post/lighting/TAA intermediates, output). A reused
    /// texture counts again on each checkout.
    pub pooled_textures_acquired: usize,
    /// Estimated bytes of those checkouts (`Rgba16Float`, driver
    /// padding excluded), summed over checkouts.
    pub pooled_texture_bytes_acquired: u64,
    /// Scratch buffers obtained for this frame (params, geometry,
    /// lighting), split into newly created and pool-reused below.
    pub scratch_buffers: usize,
    /// Of [`Self::scratch_buffers`], how many were newly created
    /// because no completed pool entry fit.
    pub scratch_buffers_created: usize,
    /// Of [`Self::scratch_buffers`], how many were reused from the
    /// scratch pool.
    pub scratch_buffers_reused: usize,
    /// Total size of the scratch buffers obtained, in bytes.
    pub scratch_bytes: u64,
    /// Pipelines compiled during this `finish` (lazy first use).
    /// Zero once every phase the frame uses is warmed up; a
    /// nonzero value explains a one-frame CPU spike.
    pub pipelines_created: usize,
    /// Pool snapshot after submit: estimated bytes checked out
    /// (including this frame's pooled output, when it has one, and
    /// retained temporal history) and retained for reuse. See
    /// [`PoolStats`].
    pub pool: PoolStats,
    /// CPU time in the encode + submit phase of `finish`
    /// (target validation, planar plane allocation, and any
    /// waiting are excluded).
    pub cpu_encode_submit: Duration,
}

/// Intermediate texture pool occupancy.
///
/// From [`Ephekta::texture_pool_stats`] or [`FrameStats::pool`].
/// Byte counts are estimates (`width * height *
/// bytes-per-pixel`, driver padding excluded) — the same
/// accounting the budget enforces.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct PoolStats {
    /// Estimated bytes currently checked out (working/output
    /// textures of in-flight or retained frames, temporal history).
    pub live_bytes: u64,
    /// Estimated bytes retained in the pool for reuse. These are
    /// evicted oldest-first when a new checkout needs the budget.
    pub pooled_bytes: u64,
    /// The budget capping `live_bytes + pooled_bytes` (see
    /// [`Ephekta::with_pool_budget`]).
    pub budget_bytes: u64,
}

/// All failures are reported here; the crate does not panic.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    Ngpu(NgpuError),
    /// Frame size contains zero.
    InvalidSize([u32; 2]),
    /// No bindless id for a texture (wrong texture kind, etc.).
    MissingBindlessId(&'static str),
    /// Non-finite or non-positive transform / opacity value.
    InvalidLayer(&'static str),
    /// Invalid instance parameters.
    InvalidInstance,
    /// Invalid post effect parameters.
    InvalidEffect,
    /// Invalid lighting scene parameters.
    InvalidLighting,
    /// Ray-query shadows requested on an adapter without `RAY_QUERY`.
    RayQueryUnsupported,
    /// Invalid TAA / upscale parameters.
    InvalidTemporal,
    /// Output target texture cannot receive the finished frame:
    /// wrong size, unsupported format, or no storage-write view.
    InvalidOutputTarget(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ngpu(e) => write!(f, "{e}"),
            Self::InvalidSize(size) => write!(f, "invalid frame size {size:?}"),
            Self::MissingBindlessId(label) => write!(f, "no bindless id for {label}"),
            Self::InvalidLayer(what) => write!(f, "invalid layer: {what}"),
            Self::InvalidInstance => write!(f, "invalid instance parameters"),
            Self::InvalidEffect => write!(f, "invalid post effect parameters"),
            Self::InvalidLighting => write!(f, "invalid lighting parameters"),
            Self::RayQueryUnsupported => {
                write!(f, "adapter does not support ray query")
            }
            Self::InvalidTemporal => write!(f, "invalid temporal parameters"),
            Self::InvalidOutputTarget(what) => {
                write!(f, "invalid output target: {what}")
            }
        }
    }
}

impl std::error::Error for Error {}

impl From<NgpuError> for Error {
    fn from(e: NgpuError) -> Self {
        Self::Ngpu(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Description of one frame.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct FrameDesc {
    pub size: [u32; 2],
    pub working: WorkingSpace,
    pub output: Output,
    pub tone_map: ToneMap,
    /// Static HDR metadata attached to the finished frame's
    /// [`ColorMeta`] (see [`FrameDesc::with_hdr`]).
    pub hdr: Option<HdrMetadata>,
}

impl FrameDesc {
    /// Defaults: [`WorkingSpace::Linear709`], [`Output::SdrSrgb`],
    /// [`ToneMap::Auto`]. Adjust with the `with_*` methods; struct
    /// literals are not part of the API.
    #[must_use]
    pub const fn new(size: [u32; 2]) -> Self {
        Self {
            size,
            working: WorkingSpace::Linear709,
            output: Output::SdrSrgb,
            tone_map: ToneMap::Auto,
            hdr: None,
        }
    }

    #[must_use]
    pub const fn with_size(mut self, size: [u32; 2]) -> Self {
        self.size = size;
        self
    }

    #[must_use]
    pub const fn with_working(mut self, working: WorkingSpace) -> Self {
        self.working = working;
        self
    }

    #[must_use]
    pub const fn with_output(mut self, output: Output) -> Self {
        self.output = output;
        self
    }

    #[must_use]
    pub const fn with_tone_map(mut self, tone_map: ToneMap) -> Self {
        self.tone_map = tone_map;
        self
    }

    /// Attach static HDR metadata (mastering volume, `MaxCLL`,
    /// `MaxFALL`) to the finished frame. It is carried verbatim
    /// into [`OutputFrame::meta`] / [`TargetFrame::meta`]; ephekta
    /// does not measure content light levels, so the values are
    /// the caller's claim about the output (meaningful for the
    /// HDR outputs; attached as given for any output).
    #[must_use]
    pub const fn with_hdr(mut self, hdr: HdrMetadata) -> Self {
        self.hdr = Some(hdr);
        self
    }
}

/// Planar encoder output: pixel format plus the color metadata of
/// the signal written into the planes. Used by
/// [`Frame::finish_planar`] / [`Frame::finish_to_planar`].
///
/// The finished frame size must be even in both axes (4:2:0 chroma
/// is half resolution). Chroma is downsampled by bilinear sampling
/// the full-resolution chroma at each texel's sited center
/// (`meta.chroma_siting`), the same kernel the composite pass uses
/// to upsample, so a planar round trip is consistent. Alpha is not
/// carried: planar formats have no alpha channel.
///
/// Tone mapping follows [`FrameDesc::tone_map`]: [`ToneMap::Auto`]
/// resolves to ACES for SDR transfers (BT.709 / sRGB) and none for
/// PQ / HLG. [`FrameDesc::output`] does not apply to planar output;
/// the transfer comes from `meta`. PQ keeps the working-space
/// convention 1.0 = 1000 nits, HLG scene white 1.0.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PlanarOutputDesc {
    pub format: VideoFormat,
    pub meta: ColorMeta,
}

impl PlanarOutputDesc {
    #[must_use]
    pub const fn new(format: VideoFormat, meta: ColorMeta) -> Self {
        Self { format, meta }
    }

    /// NV12, BT.709 limited (the common SDR encoder input).
    #[must_use]
    pub const fn nv12_bt709_limited() -> Self {
        Self::new(VideoFormat::Nv12, ColorMeta::bt709_limited())
    }

    /// YUV420P, BT.709 limited.
    #[must_use]
    pub const fn yuv420p_bt709_limited() -> Self {
        Self::new(VideoFormat::Yuv420p, ColorMeta::bt709_limited())
    }

    /// P010, BT.2020 PQ limited (HDR10-style encoder input).
    #[must_use]
    pub const fn p010_bt2020_pq_limited() -> Self {
        Self::new(VideoFormat::P010, ColorMeta::bt2020_pq_limited())
    }

    #[must_use]
    pub const fn with_format(mut self, format: VideoFormat) -> Self {
        self.format = format;
        self
    }

    #[must_use]
    pub const fn with_meta(mut self, meta: ColorMeta) -> Self {
        self.meta = meta;
        self
    }

    /// Code bits per sample: 10 for P010, 8 otherwise.
    #[must_use]
    pub const fn bits(self) -> u32 {
        match self.format {
            VideoFormat::P010 => 10,
            VideoFormat::Nv12 | VideoFormat::Yuv420p => 8,
        }
    }

    const fn validate(self) -> Result<()> {
        if matches!(self.meta.matrix, Matrix::Identity) {
            return Err(Error::InvalidOutputTarget(
                "planar output needs a YCbCr matrix, not Identity",
            ));
        }
        if matches!(self.meta.transfer, Transfer::Linear) {
            return Err(Error::InvalidOutputTarget(
                "planar output needs a nonlinear transfer, not Linear",
            ));
        }
        Ok(())
    }
}

/// Expected plane layout for planar output: `(size, formats, mode)`
/// per plane. `formats` lists acceptable texture formats (P010
/// planes may be packed bytes or true 16-bit views); the shader mode
/// follows the format actually supplied.
fn planar_plane_layout(
    format: VideoFormat,
    size: [u32; 2],
) -> Vec<([u32; 2], &'static [TextureFormat])> {
    let half = [size[0] / 2, size[1] / 2];
    match format {
        VideoFormat::Nv12 => vec![
            (size, &[TextureFormat::R8Unorm][..]),
            (half, &[TextureFormat::Rg8Unorm][..]),
        ],
        VideoFormat::Yuv420p => vec![
            (size, &[TextureFormat::R8Unorm][..]),
            (half, &[TextureFormat::R8Unorm][..]),
            (half, &[TextureFormat::R8Unorm][..]),
        ],
        VideoFormat::P010 => vec![
            (
                size,
                &[TextureFormat::Rg8Unorm, TextureFormat::R16Unorm][..],
            ),
            (
                half,
                &[TextureFormat::Rgba8Unorm, TextureFormat::Rg16Unorm][..],
            ),
        ],
    }
}

/// Shader mode for one plane, from format + plane index + the
/// texture format actually supplied (see `shader/planar.slang`).
const fn planar_plane_mode(
    format: VideoFormat,
    index: usize,
    texture_format: TextureFormat,
) -> u32 {
    match (format, index) {
        (VideoFormat::Nv12 | VideoFormat::Yuv420p, 0) => 0,
        (VideoFormat::Nv12, _) => 1,
        (VideoFormat::Yuv420p, 1) => 2,
        (VideoFormat::Yuv420p, _) => 3,
        (VideoFormat::P010, 0) => match texture_format {
            TextureFormat::R16Unorm => 6,
            _ => 4,
        },
        (VideoFormat::P010, _) => match texture_format {
            TextureFormat::Rg16Unorm => 7,
            _ => 5,
        },
    }
}

/// Blend mode, applied in linear working space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum Blend {
    #[default]
    Normal,
    Add,
    Screen,
    Multiply,
    Overlay,
    Lighten,
    Darken,
    /// Multiply destination alpha by source alpha.
    AlphaMask,
    /// Multiply destination alpha by source luma.
    LumaMask,
}

impl Blend {
    const fn code(self) -> u32 {
        match self {
            Self::Normal => 0,
            Self::Add => 1,
            Self::Screen => 2,
            Self::Multiply => 3,
            Self::Overlay => 4,
            Self::Lighten => 5,
            Self::Darken => 6,
            Self::AlphaMask => 7,
            Self::LumaMask => 8,
        }
    }
}

/// Source rectangle (pixels) shown by a layer. The cropped region is
/// the layer's natural size: at scale 1 it occupies exactly
/// `size` frame pixels, it is not stretched to the frame.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct CropRect {
    /// Top-left corner in source pixels.
    pub origin: [f32; 2],
    /// Extent in source pixels; must be positive and inside the source.
    pub size: [f32; 2],
}

impl CropRect {
    #[must_use]
    pub const fn new(origin: [f32; 2], size: [f32; 2]) -> Self {
        Self { origin, size }
    }
}

/// Layer placement in frame pixels.
///
/// The layer's natural size is its (cropped) source size. `scale`
/// multiplies that size, so identity places the source at its actual
/// pixel size with its top-left at the frame origin; a source smaller
/// than the frame no longer stretches to fill it. Use
/// [`Self::fit_contain`] / [`Self::fit_cover`] for aspect-preserving
/// frame fits.
///
/// `anchor` is a point in cropped-layer pixels (default the top-left
/// corner); `translate` is where that point lands in the frame, and
/// `rotation` (radians) rotates about it. A negative `scale` component
/// flips the layer about the anchor.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Transform {
    pub translate: [f32; 2],
    pub scale: [f32; 2],
    pub rotation: f32,
    pub anchor: [f32; 2],
    pub crop: Option<CropRect>,
}

impl Transform {
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            translate: [0.0, 0.0],
            scale: [1.0, 1.0],
            rotation: 0.0,
            anchor: [0.0, 0.0],
            crop: None,
        }
    }

    #[must_use]
    pub const fn with_anchor(mut self, anchor: [f32; 2]) -> Self {
        self.anchor = anchor;
        self
    }

    #[must_use]
    pub const fn with_crop(mut self, crop: CropRect) -> Self {
        self.crop = Some(crop);
        self
    }

    #[expect(clippy::cast_precision_loss)]
    /// Natural size centered in the frame. `layer_size` is the
    /// displayed (cropped) size in source pixels.
    #[must_use]
    pub fn centered(frame_size: [u32; 2], layer_size: [f32; 2]) -> Self {
        Self::identity()
            .with_anchor([layer_size[0] / 2.0, layer_size[1] / 2.0])
            .with_translate([frame_size[0] as f32 / 2.0, frame_size[1] as f32 / 2.0])
    }

    /// Aspect-preserving fit wholly inside the frame (letterbox).
    #[must_use]
    pub fn fit_contain(frame_size: [u32; 2], layer_size: [f32; 2]) -> Self {
        Self::fit(frame_size, layer_size, f32::min)
    }

    /// Aspect-preserving fit covering the whole frame (overflow cropped
    /// by the frame edge).
    #[must_use]
    pub fn fit_cover(frame_size: [u32; 2], layer_size: [f32; 2]) -> Self {
        Self::fit(frame_size, layer_size, f32::max)
    }

    #[expect(clippy::cast_precision_loss)]
    fn fit(frame_size: [u32; 2], layer_size: [f32; 2], pick: fn(f32, f32) -> f32) -> Self {
        let mut transform = Self::centered(frame_size, layer_size);
        if layer_size[0] > 0.0 && layer_size[1] > 0.0 {
            let scale = pick(
                frame_size[0] as f32 / layer_size[0],
                frame_size[1] as f32 / layer_size[1],
            );
            transform.scale = [scale, scale];
        }
        transform
    }

    #[must_use]
    pub const fn with_translate(mut self, translate: [f32; 2]) -> Self {
        self.translate = translate;
        self
    }

    /// Scale relative to natural size; a negative component flips
    /// the layer about the anchor.
    #[must_use]
    pub const fn with_scale(mut self, scale: [f32; 2]) -> Self {
        self.scale = scale;
        self
    }

    /// Rotation in radians about the anchor.
    #[must_use]
    pub const fn with_rotation(mut self, rotation: f32) -> Self {
        self.rotation = rotation;
        self
    }
}

impl Default for Transform {
    fn default() -> Self {
        Self::identity()
    }
}

/// Layer input: an RGBA texture or a planar video frame.
/// Plane layout follows ngpu's video module (NV12: R8 + Rg8,
/// YUV420P: R8 x3, P010: Rg8 + Rgba8 holding raw 16-bit codes).
#[derive(Clone, Copy)]
#[non_exhaustive]
pub enum LayerSource<'a> {
    Rgba(&'a Texture),
    Video(&'a PlanarVideoFrame),
}

struct LayerRecord {
    planes: [Texture; 3],
    mode: u32,
    src_size: [u32; 2],
    meta: ColorMeta,
    transform: Transform,
    blend: Blend,
    opacity: f32,
}

/// ephekta context. ngpu handles are lightweight shared references;
/// clones are retained.
pub struct Ephekta {
    device: Device,
    queue: Queue,
    pool: TexturePool,
    pool_budget: u64,
    pipelines: PipelineCache,
    /// SVGF history: (shaded, visibility, size) of the previous frame.
    history: RefCell<Option<(SharedTexture, SharedTexture, [u32; 2])>>,
    /// TAA history: (resolved, size) of the previous frame.
    taa_history: RefCell<Option<(SharedTexture, [u32; 2])>>,
    /// Reusable per-frame scratch buffers (params, geometry, lighting).
    /// An entry is handed out again only after the submission that last
    /// used it has completed, so a host `write_buffer` into it can never
    /// race GPU reads from an in-flight frame.
    scratch_pool: RefCell<Vec<ScratchBuffer>>,
}

/// One pooled scratch buffer and the last submission that read it.
struct ScratchBuffer {
    buffer: Buffer,
    stride: u32,
    last_use: Option<SubmissionIndex>,
}

/// Cap on retained scratch buffers; geometry tile lists alone can
/// reach tens of MiB, so the largest entries are evicted past this.
const SCRATCH_POOL_BUDGET: u64 = 128 << 20;

/// One compute pipeline ephekta can create. Creation is lazy: a
/// kind is compiled the first time a frame (or readback) needs it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PipelineKind {
    Clear,
    Composite,
    Output,
    Readback,
    GeomCull,
    GeomBinCount,
    GeomScan,
    GeomBinFill,
    GeomRaster,
    GeomResolve,
    Post,
    LightVisibility,
    LightShade,
    LightTemporal,
    LightAtrous,
    LightShadeRt,
    Temporal,
    Planar,
}

impl PipelineKind {
    /// Total number of pipelines in a fully warmed cache.
    const COUNT: usize = 18;

    fn create(self, device: &Device) -> Result<ComputePipeline> {
        match self {
            Self::Clear => pipeline(device, "ephekta-clear", include_str!("shader/clear.slang")),
            Self::Composite => pipeline(
                device,
                "ephekta-composite",
                include_str!("shader/composite.slang"),
            ),
            Self::Output => pipeline(
                device,
                "ephekta-output",
                include_str!("shader/output.slang"),
            ),
            Self::Readback => pipeline(
                device,
                "ephekta-readback",
                include_str!("shader/readback.slang"),
            ),
            Self::GeomCull => geom_pipeline(
                device,
                "ephekta-geom-cull",
                include_str!("shader/geom_cull.slang"),
            ),
            Self::GeomBinCount => geom_pipeline(
                device,
                "ephekta-geom-bin-count",
                include_str!("shader/geom_bin_count.slang"),
            ),
            Self::GeomScan => geom_pipeline(
                device,
                "ephekta-geom-scan",
                include_str!("shader/geom_scan.slang"),
            ),
            Self::GeomBinFill => geom_pipeline(
                device,
                "ephekta-geom-bin-fill",
                include_str!("shader/geom_bin_fill.slang"),
            ),
            Self::GeomRaster => geom_pipeline(
                device,
                "ephekta-geom-raster",
                include_str!("shader/geom_raster.slang"),
            ),
            Self::GeomResolve => pipeline(
                device,
                "ephekta-geom-resolve",
                include_str!("shader/geom_resolve.slang"),
            ),
            Self::Post => pipeline(device, "ephekta-post", include_str!("shader/post.slang")),
            Self::LightVisibility => lighting_pipeline(
                device,
                "ephekta-light-visibility",
                include_str!("shader/lighting_visibility.slang"),
            ),
            Self::LightShade => lighting_pipeline(
                device,
                "ephekta-light-shade",
                include_str!("shader/lighting_shade.slang"),
            ),
            Self::LightTemporal => lighting_pipeline(
                device,
                "ephekta-light-temporal",
                include_str!("shader/lighting_temporal.slang"),
            ),
            Self::LightAtrous => lighting_pipeline(
                device,
                "ephekta-light-atrous",
                include_str!("shader/lighting_atrous.slang"),
            ),
            Self::LightShadeRt => lighting_pipeline(
                device,
                "ephekta-light-shade-rt",
                include_str!("shader/lighting_rt.slang"),
            ),
            Self::Temporal => pipeline(
                device,
                "ephekta-temporal",
                include_str!("shader/temporal.slang"),
            ),
            Self::Planar => pipeline(
                device,
                "ephekta-planar",
                include_str!("shader/planar.slang"),
            ),
        }
    }
}

/// Lazily created compute pipelines, shareable between [`Ephekta`]
/// instances on the same device.
///
/// Obtain one from [`Ephekta::pipeline_cache`] and pass it to
/// [`Ephekta::with_pipeline_cache`] for another instance (preview +
/// export, say): pipelines the first instance already compiled are
/// reused instead of recompiled, and pipelines neither instance
/// uses are never compiled at all. Cloning a cache is cheap; all
/// clones share the same pipelines.
///
/// A cache is bound to the device of the instance it came from.
/// Passing it to an instance built on a different device makes
/// pipeline creation and binding fail validation at submit time;
/// share caches only between instances on one device.
#[derive(Clone)]
pub struct PipelineCache {
    inner: Arc<Mutex<PipelineCacheInner>>,
}

struct PipelineCacheInner {
    device: Device,
    clear: Option<ComputePipeline>,
    composite: Option<ComputePipeline>,
    output: Option<ComputePipeline>,
    readback: Option<ComputePipeline>,
    geom_cull: Option<ComputePipeline>,
    geom_bin_count: Option<ComputePipeline>,
    geom_scan: Option<ComputePipeline>,
    geom_bin_fill: Option<ComputePipeline>,
    geom_raster: Option<ComputePipeline>,
    geom_resolve: Option<ComputePipeline>,
    post: Option<ComputePipeline>,
    light_visibility: Option<ComputePipeline>,
    light_shade: Option<ComputePipeline>,
    light_temporal: Option<ComputePipeline>,
    light_atrous: Option<ComputePipeline>,
    light_shade_rt: Option<ComputePipeline>,
    temporal: Option<ComputePipeline>,
    planar: Option<ComputePipeline>,
    created: usize,
}

impl PipelineCache {
    fn new(device: &Device) -> Self {
        Self {
            inner: Arc::new(Mutex::new(PipelineCacheInner {
                device: device.clone(),
                clear: None,
                composite: None,
                output: None,
                readback: None,
                geom_cull: None,
                geom_bin_count: None,
                geom_scan: None,
                geom_bin_fill: None,
                geom_raster: None,
                geom_resolve: None,
                post: None,
                light_visibility: None,
                light_shade: None,
                light_temporal: None,
                light_atrous: None,
                light_shade_rt: None,
                temporal: None,
                planar: None,
                created: 0,
            })),
        }
    }

    /// Pipelines compiled so far, out of
    /// [`Self::pipeline_count`]. Zero right after
    /// [`Ephekta::new`]; grows on first use of each phase.
    #[must_use]
    pub fn created_count(&self) -> usize {
        self.lock().created
    }

    /// Total pipelines a fully warmed cache holds.
    #[must_use]
    pub const fn pipeline_count(&self) -> usize {
        PipelineKind::COUNT
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, PipelineCacheInner> {
        // A poisoned lock only means another thread panicked while
        // compiling; the slots are still consistent (a pipeline is
        // stored only after creation succeeds), so keep using it.
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The pipeline for `kind`, compiling and caching it on first
    /// use. The returned handle is a cheap shared reference.
    #[expect(
        clippy::significant_drop_tightening,
        reason = "the guard must stay held across compilation so two instances cannot compile the same pipeline twice"
    )]
    fn get(&self, kind: PipelineKind) -> Result<ComputePipeline> {
        let mut guard = self.lock();
        // Destructure so the slot borrow does not block `created`.
        let PipelineCacheInner {
            device,
            clear,
            composite,
            output,
            readback,
            geom_cull,
            geom_bin_count,
            geom_scan,
            geom_bin_fill,
            geom_raster,
            geom_resolve,
            post,
            light_visibility,
            light_shade,
            light_temporal,
            light_atrous,
            light_shade_rt,
            temporal,
            planar,
            created,
        } = &mut *guard;
        let slot = match kind {
            PipelineKind::Clear => clear,
            PipelineKind::Composite => composite,
            PipelineKind::Output => output,
            PipelineKind::Readback => readback,
            PipelineKind::GeomCull => geom_cull,
            PipelineKind::GeomBinCount => geom_bin_count,
            PipelineKind::GeomScan => geom_scan,
            PipelineKind::GeomBinFill => geom_bin_fill,
            PipelineKind::GeomRaster => geom_raster,
            PipelineKind::GeomResolve => geom_resolve,
            PipelineKind::Post => post,
            PipelineKind::LightVisibility => light_visibility,
            PipelineKind::LightShade => light_shade,
            PipelineKind::LightTemporal => light_temporal,
            PipelineKind::LightAtrous => light_atrous,
            PipelineKind::LightShadeRt => light_shade_rt,
            PipelineKind::Temporal => temporal,
            PipelineKind::Planar => planar,
        };
        if let Some(pipeline) = slot {
            return Ok(pipeline.clone());
        }
        // Compile while holding the lock: first use of one pipeline
        // serializes against other first uses, which is preferable
        // to compiling the same shader twice from two instances.
        let pipeline = kind.create(device)?;
        *created += 1;
        *slot = Some(pipeline.clone());
        Ok(pipeline)
    }
}

fn geom_pipeline(device: &Device, label: &str, entry: &str) -> Result<ComputePipeline> {
    let source = format!("{}{}", include_str!("shader/geom_common.slang"), entry);
    pipeline(device, label, &source)
}

fn lighting_pipeline(device: &Device, label: &str, entry: &str) -> Result<ComputePipeline> {
    let source = format!("{}{}", include_str!("shader/lighting_common.slang"), entry);
    pipeline(device, label, &source)
}

fn pipeline(device: &Device, label: &str, source: &str) -> Result<ComputePipeline> {
    let shader = device.create_shader(&ShaderDesc {
        label: Some(label),
        source,
        gpu_types: &[],
    })?;
    Ok(device.create_compute_pipeline(&ComputePipelineDesc {
        label: Some(label),
        shader: &shader,
    })?)
}

impl Ephekta {
    /// Create a context. No shaders are compiled here: pipelines
    /// are created lazily on first use (see [`PipelineCache`]), so
    /// construction cannot fail on a shader this caller never uses.
    /// The `Result` is kept for signature stability.
    ///
    /// # Errors
    ///
    /// Currently none; kept fallible so future construction-time
    /// setup does not break callers.
    pub fn new(device: &Device, queue: &Queue) -> Result<Self> {
        Self::with_pool_budget(device, queue, DEFAULT_POOL_BUDGET)
    }

    /// [`Self::new`] with an explicit intermediate texture pool
    /// budget in bytes.
    ///
    /// The budget caps checked-out plus retained intermediate
    /// textures (working, post/lighting/TAA intermediates, pooled
    /// output, temporal history), accounted by estimated bytes.
    /// Exhaustion behavior is fixed:
    ///
    /// - A checkout that fits once retained textures are evicted
    ///   succeeds: retained entries are evicted oldest-first
    ///   (destroyed) to make room. The pool never waits for
    ///   in-flight work and never exceeds the budget.
    /// - A checkout that cannot fit even with an empty retained
    ///   pool — checked-out bytes alone plus the request exceed
    ///   the budget — fails the `finish*` call with
    ///   [`Error::Ngpu`] ("texture pool exhausted: … bytes
    ///   requested, budget … bytes"). The frame is not submitted. Holding many [`OutputFrame`]s (or a large
    ///   history) while finishing more frames is how this is hit;
    ///   dropping outputs, waiting, or raising the budget are the
    ///   remedies.
    ///
    /// [`Self::texture_pool_stats`] reports current occupancy;
    /// [`FrameStats::pool`] snapshots it after each submit.
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn with_pool_budget(device: &Device, queue: &Queue, budget_bytes: u64) -> Result<Self> {
        Ok(Self::with_pipeline_cache(
            device,
            queue,
            budget_bytes,
            PipelineCache::new(device),
        ))
    }

    /// Create a context sharing `pipelines` with another instance
    /// on the same `device` (see [`PipelineCache`]): already
    /// compiled pipelines are reused, the rest still compile
    /// lazily on first use by either instance. The texture pool,
    /// temporal history, and scratch pool stay per-instance, so a
    /// preview and an export instance do not share history.
    #[must_use]
    pub fn with_pipeline_cache(
        device: &Device,
        queue: &Queue,
        budget_bytes: u64,
        pipelines: PipelineCache,
    ) -> Self {
        Self {
            device: device.clone(),
            queue: queue.clone(),
            pool: TexturePool::new(device, queue, budget_bytes),
            pool_budget: budget_bytes,
            pipelines,
            history: RefCell::new(None),
            taa_history: RefCell::new(None),
            scratch_pool: RefCell::new(Vec::new()),
        }
    }

    /// This instance's pipeline cache, for sharing with another
    /// instance on the same device via
    /// [`Self::with_pipeline_cache`]. Cheap to clone.
    #[must_use]
    pub fn pipeline_cache(&self) -> PipelineCache {
        self.pipelines.clone()
    }

    /// Begin recording a frame.
    ///
    /// Several frames may be recorded at the same time from one
    /// context (for example a preview frame and an export frame
    /// recorded alternately); recording only stores operations, and
    /// each [`Frame::finish`] encodes and submits independently.
    ///
    /// Temporal history (TAA and SVGF) is shared by the context and
    /// is consumed and replaced at `finish` time, not at `begin`
    /// time. Finish order therefore defines the history chain: the
    /// first frame to finish accumulates against the retained
    /// history and installs its own result, and the next frame to
    /// finish accumulates against that. Interleaving two temporal
    /// streams on one context mixes their history; use separate
    /// contexts (or [`Ephekta::reset_history`] between finishes)
    /// when streams must stay independent.
    ///
    /// # Errors
    ///
    /// Frame size contains zero.
    pub fn begin(&self, desc: FrameDesc) -> Result<Frame<'_>> {
        if desc.size[0] == 0 || desc.size[1] == 0 {
            return Err(Error::InvalidSize(desc.size));
        }
        let mut graph = Graph::new();
        graph.push(Pass::Clear);
        Ok(Frame {
            fx: self,
            current_size: desc.size,
            desc,
            graph,
            ops: Vec::new(),
            layers_recorded: 0,
            taa_recorded: false,
            upscale_recorded: false,
            scratch: RefCell::new(Vec::new()),
            stats: RefCell::new(FrameStats::default()),
        })
    }

    /// Discard the retained TAA and SVGF history.
    ///
    /// Call this on a scene cut or seek, before [`Ephekta::begin`]
    /// for the first frame of the new scene: that frame then resolves
    /// without temporal accumulation instead of ghosting the previous
    /// scene into it, and its result becomes the new history. History
    /// is also dropped automatically when the frame size changes.
    ///
    /// Idempotent, and safe while the previous submission is still
    /// in flight: the history textures return to the pool and are
    /// not reused until the work that wrote them has retired.
    ///
    /// May be called while frames are recorded but not yet
    /// finished; it affects the next `finish` that would have
    /// consumed the discarded history.
    pub fn reset_history(&self) {
        *self.history.borrow_mut() = None;
        *self.taa_history.borrow_mut() = None;
    }

    /// Whether the submission behind `fence` has completed on the GPU.
    /// Never blocks.
    #[must_use]
    pub fn is_complete(&self, fence: SubmissionIndex) -> bool {
        self.queue.is_complete(fence)
    }

    /// Wait at most `timeout` for `fence`. Expiry does not cancel the
    /// submission; waiting again is allowed.
    ///
    /// # Errors
    ///
    /// Timeout, a fence from another queue, or device loss while waiting.
    pub fn wait_fence(&self, fence: SubmissionIndex, timeout: Duration) -> Result<()> {
        Ok(self.queue.wait_timeout(fence, timeout)?)
    }

    /// Reclaim completed submissions without blocking. Call once per
    /// frame when pipelining several [`Frame::finish`] submissions.
    ///
    /// # Errors
    ///
    /// Device loss while reclaiming.
    pub fn poll(&self) -> Result<()> {
        Ok(self.queue.poll(Maintain::Poll)?)
    }

    /// Scratch buffers currently retained for reuse: `(count, bytes)`.
    /// Per-frame params/geometry/lighting buffers return here after
    /// submit instead of being destroyed and recreated every frame;
    /// an entry is reused only once its last submission completed.
    #[must_use]
    pub fn scratch_pool_stats(&self) -> (usize, u64) {
        let pool = self.scratch_pool.borrow();
        (
            pool.len(),
            pool.iter().map(|entry| entry.buffer.size()).sum(),
        )
    }

    /// Intermediate texture pool occupancy against its budget.
    /// See [`Self::with_pool_budget`] for what happens when the
    /// budget is exhausted.
    #[must_use]
    pub fn texture_pool_stats(&self) -> PoolStats {
        let stats = self.pool.stats();
        PoolStats {
            live_bytes: stats.live_bytes,
            pooled_bytes: stats.pooled_bytes,
            budget_bytes: self.pool_budget,
        }
    }
}

/// One recorded operation. [`Frame::finish`] executes operations in
/// exactly the order they were recorded, so effects can sit between
/// layers (per-layer effects) and geometry/lighting can interleave
/// with compositing.
enum FrameOp {
    Layer(LayerRecord),
    Instances(geometry::InstanceBatch),
    Effect(Effect),
    Lighting(lighting::LightingScene),
    Taa(TaaOptions),
    Upscale(UpscaleOptions),
}

impl FrameOp {
    /// The internal pass this operation records as; used to verify
    /// the recorded pass order against the operations at finish.
    const fn pass(&self) -> Pass {
        match self {
            Self::Layer(_) => Pass::Composite,
            Self::Instances(_) => Pass::Geometry,
            Self::Effect(_) => Pass::Post,
            Self::Lighting(_) => Pass::Lighting,
            Self::Taa(_) => Pass::Temporal,
            Self::Upscale(_) => Pass::Upscale,
        }
    }
}

/// Frame being recorded. Operations are stored and encoded at
/// [`Frame::finish`] in recording order.
pub struct Frame<'a> {
    fx: &'a Ephekta,
    desc: FrameDesc,
    /// Working size at the current recording point: `desc.size`
    /// until an upscale is recorded, its target afterwards.
    /// Coordinates (layer transforms, instance positions) are in
    /// pixels of the working size at their recording point.
    current_size: [u32; 2],
    graph: Graph,
    ops: Vec<FrameOp>,
    layers_recorded: usize,
    taa_recorded: bool,
    upscale_recorded: bool,
    /// Scratch buffers allocated for this frame; returned to the
    /// [`Ephekta`] pool, tagged with the submission fence, at submit.
    scratch: RefCell<Vec<ScratchBuffer>>,
    /// Encoding counters accumulated for [`FrameStats`].
    stats: RefCell<FrameStats>,
}

const fn matrix_code(matrix: Matrix) -> u32 {
    match matrix {
        Matrix::Bt601 => 0,
        Matrix::Bt709 => 1,
        Matrix::Bt2020Ncl => 2,
        Matrix::Identity => 3,
    }
}

const fn transfer_code(transfer: Transfer) -> u32 {
    match transfer {
        Transfer::Linear => 0,
        Transfer::Bt709 => 1,
        Transfer::Srgb => 2,
        Transfer::Pq => 3,
        Transfer::Hlg => 4,
    }
}

const fn primaries_code(primaries: Primaries) -> u32 {
    match primaries {
        Primaries::Bt601 => 0,
        Primaries::Bt709 => 1,
        Primaries::Bt2020 => 2,
        Primaries::Srgb => 3,
    }
}

/// H.273 `chroma_sample_loc_type` numbering.
const fn chroma_siting_code(siting: ChromaSiting) -> u32 {
    match siting {
        ChromaSiting::Left => 0,
        ChromaSiting::Center => 1,
        ChromaSiting::TopLeft => 2,
        ChromaSiting::Top => 3,
        ChromaSiting::BottomLeft => 4,
        ChromaSiting::Bottom => 5,
    }
}

/// Destination pixel rectangle a layer can touch: the axis-aligned
/// bounding box of the transformed crop rectangle, clamped to the
/// frame, as `[x, y, width, height]`. `None` when the layer is
/// fully off-frame (the composite shader would early-return for
/// every pixel, so the dispatch is skipped entirely). The box is
/// padded by one pixel on each side; pixels outside the crop quad
/// still early-return in the shader, so padding is harmless and
/// the result is pixel-identical to a full-frame dispatch.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::indexing_slicing
)]
fn layer_dispatch_rect(
    transform: Transform,
    crop_size: [f32; 2],
    frame_size: [u32; 2],
) -> Option<[u32; 4]> {
    // Forward transform (inverse of the shader's): cropped-layer
    // point -> destination pixels. Computed in f64 so extreme (but
    // finite) transforms clamp instead of overflowing.
    let (sin, cos) = f64::from(transform.rotation).sin_cos();
    let mut min = [f64::INFINITY; 2];
    let mut max = [f64::NEG_INFINITY; 2];
    for corner in [
        [0.0, 0.0],
        [f64::from(crop_size[0]), 0.0],
        [0.0, f64::from(crop_size[1])],
        [f64::from(crop_size[0]), f64::from(crop_size[1])],
    ] {
        let local = [
            (corner[0] - f64::from(transform.anchor[0])) * f64::from(transform.scale[0]),
            (corner[1] - f64::from(transform.anchor[1])) * f64::from(transform.scale[1]),
        ];
        let dst = [
            f64::from(transform.translate[0]) + cos.mul_add(local[0], -sin * local[1]),
            f64::from(transform.translate[1]) + sin.mul_add(local[0], cos * local[1]),
        ];
        for axis in 0..2 {
            min[axis] = min[axis].min(dst[axis]);
            max[axis] = max[axis].max(dst[axis]);
        }
    }
    let mut rect = [0u32; 4];
    for axis in 0..2 {
        let lo = (min[axis].floor() - 1.0).clamp(0.0, f64::from(frame_size[axis]));
        let hi = (max[axis].ceil() + 1.0).clamp(0.0, f64::from(frame_size[axis]));
        if hi <= lo {
            return None;
        }
        rect[axis] = lo as u32;
        rect[axis + 2] = (hi - lo) as u32;
    }
    Some(rect)
}

impl Frame<'_> {
    #[expect(clippy::cast_precision_loss)]
    /// Composite one layer over the layers below it.
    ///
    /// # Errors
    ///
    /// Transform or opacity is non-finite, scale is zero, or the crop
    /// rectangle is empty or outside the source.
    pub fn layer(
        &mut self,
        source: LayerSource<'_>,
        meta: ColorMeta,
        transform: Transform,
        blend: Blend,
        opacity: f32,
    ) -> Result<()> {
        let finite = transform.translate.iter().all(|v| v.is_finite())
            && transform.scale.iter().all(|v| v.is_finite() && *v != 0.0)
            && transform.rotation.is_finite()
            && transform.anchor.iter().all(|v| v.is_finite())
            && opacity.is_finite();
        if !finite {
            return Err(Error::InvalidLayer("non-finite transform or opacity"));
        }
        let record = match source {
            LayerSource::Rgba(texture) => LayerRecord {
                planes: [texture.clone(), texture.clone(), texture.clone()],
                mode: 0,
                src_size: [texture.width(), texture.height()],
                meta,
                transform,
                blend,
                opacity,
            },
            LayerSource::Video(frame) => {
                let planes = frame.planes();
                let first = planes
                    .first()
                    .ok_or(Error::InvalidLayer("video frame has no planes"))?;
                let pick = |i: usize| planes.get(i).unwrap_or(first).clone();
                LayerRecord {
                    planes: [pick(0), pick(1), pick(2)],
                    mode: match frame.format() {
                        VideoFormat::Nv12 => 1,
                        VideoFormat::Yuv420p => 2,
                        VideoFormat::P010 => 3,
                    },
                    src_size: [frame.width(), frame.height()],
                    meta,
                    transform,
                    blend,
                    opacity,
                }
            }
        };
        if let Some(crop) = transform.crop {
            let inside = crop.origin.iter().chain(&crop.size).all(|v| v.is_finite())
                && crop.origin.iter().all(|v| *v >= 0.0)
                && crop.size.iter().all(|v| *v > 0.0)
                && crop.origin[0] + crop.size[0] <= record.src_size[0] as f32
                && crop.origin[1] + crop.size[1] <= record.src_size[1] as f32;
            if !inside {
                return Err(Error::InvalidLayer("crop outside source"));
            }
        }
        self.layers_recorded += 1;
        self.ops.push(FrameOp::Layer(record));
        self.graph.push(Pass::Composite);
        Ok(())
    }

    /// Composite an imported frame with its stored color metadata.
    ///
    /// # Errors
    ///
    /// As [`Self::layer`].
    pub fn imported_layer(
        &mut self,
        imported: &ImportedFrame,
        transform: Transform,
        blend: Blend,
        opacity: f32,
    ) -> Result<()> {
        self.layer(
            LayerSource::Video(imported.frame()),
            imported.meta(),
            transform,
            blend,
            opacity,
        )
    }

    /// Composite an imported RGBA texture with its stored metadata.
    ///
    /// # Errors
    ///
    /// As [`Self::layer`].
    pub fn imported_texture_layer(
        &mut self,
        imported: &ImportedTexture,
        transform: Transform,
        blend: Blend,
        opacity: f32,
    ) -> Result<()> {
        self.layer(
            LayerSource::Rgba(imported.texture()),
            imported.meta(),
            transform,
            blend,
            opacity,
        )
    }

    /// Record instanced SDF shapes/glyphs (GPU culled, tile binned,
    /// weighted-blended OIT). Drawn at this point in the recording
    /// order, over everything recorded before it.
    ///
    /// # Errors
    ///
    /// Invalid instance parameters, or glyphs without an atlas.
    pub fn instances(&mut self, instances: &[Instance], atlas: Option<&Texture>) -> Result<()> {
        for instance in instances {
            instance.validate()?;
            if instance.shape == Shape::Glyph && atlas.is_none() {
                return Err(Error::InvalidInstance);
            }
        }
        self.ops.push(FrameOp::Instances(geometry::InstanceBatch {
            instances: instances.to_vec(),
            atlas: atlas.cloned(),
        }));
        self.graph.push(Pass::Geometry);
        Ok(())
    }

    /// Record a post effect. Applied at this point in the recording
    /// order: record it between layers for a per-layer effect, or
    /// after all layers for a full-frame effect.
    ///
    /// # Errors
    ///
    /// Invalid effect parameters.
    pub fn effect(&mut self, effect: Effect) -> Result<()> {
        effect.validate()?;
        self.ops.push(FrameOp::Effect(effect));
        self.graph.push(Pass::Post);
        Ok(())
    }

    /// Record TAA resolve against the previous frame's resolved
    /// image (kept in [`Ephekta`]). Applied at this point in the
    /// recording order. Pair with [`temporal::jitter`].
    /// History is dropped when the working size changes, or on demand
    /// with [`Ephekta::reset_history`] (scene cut / seek).
    ///
    /// # Errors
    ///
    /// Invalid options, or TAA already recorded for this frame.
    pub fn taa(&mut self, options: TaaOptions) -> Result<()> {
        options.validate()?;
        if self.taa_recorded {
            return Err(Error::InvalidTemporal);
        }
        self.taa_recorded = true;
        self.ops.push(FrameOp::Taa(options));
        self.graph.push(Pass::Temporal);
        Ok(())
    }

    /// Record spatial upscale to `options.target`. Applied at this
    /// point in the recording order; operations recorded after it
    /// run at the target size, and the output frame takes the
    /// target size.
    ///
    /// # Errors
    ///
    /// Target outside 1x..=4x per axis of the current working
    /// size, or upscale already recorded.
    pub fn upscale(&mut self, options: UpscaleOptions) -> Result<()> {
        options.validate(self.current_size)?;
        if self.upscale_recorded {
            return Err(Error::InvalidTemporal);
        }
        self.upscale_recorded = true;
        self.current_size = options.target;
        self.ops.push(FrameOp::Upscale(options));
        self.graph.push(Pass::Upscale);
        Ok(())
    }

    fn note_pass(&self) {
        self.stats.borrow_mut().passes += 1;
    }

    fn note_dispatch(&self, x: u32, y: u32, z: u32) {
        let mut stats = self.stats.borrow_mut();
        stats.dispatches += 1;
        stats.workgroups += u64::from(x) * u64::from(y) * u64::from(z);
    }

    /// Snapshot the accumulated counters as the finished frame's
    /// [`FrameStats`], filling in the pool occupancy, pipelines
    /// compiled during `finish`, and CPU encode+submit time.
    fn finish_stats(&self, started: Instant, pipelines_before: usize) -> FrameStats {
        let mut stats = *self.stats.borrow();
        stats.pipelines_created = self
            .fx
            .pipelines
            .created_count()
            .saturating_sub(pipelines_before);
        stats.pool = self.fx.texture_pool_stats();
        stats.cpu_encode_submit = started.elapsed();
        stats
    }

    fn acquire(&self, label: &'static str, size: [u32; 2]) -> Result<SharedTexture> {
        let texture = self.fx.pool.acquire(&TextureDesc {
            label: Some(label),
            width: size[0].max(1),
            height: size[1].max(1),
            format: TextureFormat::Rgba16Float,
            kind: TextureKind::DirectInterpolated,
            flags: TextureFlags::COPY_SRC,
            mip_levels: 1,
        })?;
        let mut stats = self.stats.borrow_mut();
        stats.pooled_textures_acquired += 1;
        // Rgba16Float: 8 bytes per pixel, matching pool accounting.
        stats.pooled_texture_bytes_acquired +=
            u64::from(size[0].max(1)) * u64::from(size[1].max(1)) * 8;
        Ok(Arc::new(texture))
    }

    #[expect(clippy::too_many_arguments)]
    fn encode_post_pass(
        &self,
        encoder: &mut ngpu::api::CommandEncoder,
        dst: &SharedTexture,
        dst_size: [u32; 2],
        src: &Texture,
        aux: &Texture,
        params: &[[f32; 4]],
        lut_data: &[[f32; 3]],
        mode: u32,
    ) -> Result<()> {
        let params_buf =
            self.storage_buffer("ephekta-post-params", (params.len().max(1) * 16) as u64, 16)?;
        let mut raw = Vec::with_capacity(params.len() * 16);
        for lane in params {
            for v in lane {
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        if raw.is_empty() {
            raw.resize(16, 0);
        }
        self.fx.queue.write_buffer(&params_buf, 0, &raw)?;
        let lut_buf =
            self.storage_buffer("ephekta-post-lut", (lut_data.len().max(1) * 16) as u64, 16)?;
        let mut raw = Vec::with_capacity(lut_data.len() * 16);
        for c in lut_data {
            for v in [c[0], c[1], c[2], 1.0] {
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        if raw.is_empty() {
            raw.resize(16, 0);
        }
        self.fx.queue.write_buffer(&lut_buf, 0, &raw)?;
        let dst_id = dst
            .texture()
            .bindless_id(ResourceAccess::Write, 0)
            .ok_or(Error::MissingBindlessId("post dst"))?;
        let src_id = src
            .bindless_id(ResourceAccess::Read, 0)
            .ok_or(Error::MissingBindlessId("post src"))?;
        let aux_id = aux
            .bindless_id(ResourceAccess::Read, 0)
            .ok_or(Error::MissingBindlessId("post aux"))?;
        self.note_pass();
        let mut pass = encoder.begin_compute_pass(Some("ephekta-post"));
        pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::Post)?);
        pass.set_bindings(
            &[
                dst_id,
                src_id,
                aux_id,
                Self::buffer_id(&params_buf, ResourceAccess::Read, "post params")?,
                Self::buffer_id(&lut_buf, ResourceAccess::Read, "post lut")?,
            ],
            &[
                dst_size[0],
                dst_size[1],
                src.width(),
                src.height(),
                aux.width(),
                aux.height(),
                mode,
            ],
        );
        pass.declare_uses(&[
            ResourceUse::texture(dst.texture(), Access::WRITE),
            ResourceUse::texture(src, Access::READ | Access::SAMPLED),
            ResourceUse::texture(aux, Access::READ | Access::SAMPLED),
            ResourceUse::buffer(&params_buf, Access::READ),
            ResourceUse::buffer(&lut_buf, Access::READ),
        ]);
        self.note_dispatch(dst_size[0].div_ceil(16), dst_size[1].div_ceil(16), 1);
        pass.dispatch_workgroups(dst_size[0].div_ceil(16), dst_size[1].div_ceil(16), 1);
        Ok(())
    }

    // Consecutive pointwise effects (Grade/Curves/Hsl/Lut3d) are
    // deliberately not fused into one dispatch: each pass rounds
    // through an Rgba16Float intermediate, and a fused pass keeping
    // f32 registers between steps would change pixel values (not
    // semantics-preserving), while emulating the half rounding and
    // arbitrary op sequences (including multiple LUT buffers) in
    // one shader is complexity without a measured need. Revisit
    // only with 4K measurements showing pointwise passes dominate.
    #[expect(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        clippy::needless_pass_by_value
    )]
    fn apply_effect(
        &self,
        encoder: &mut ngpu::api::CommandEncoder,
        working: SharedTexture,
        effect: &Effect,
    ) -> Result<SharedTexture> {
        let size = [working.texture().width(), working.texture().height()];
        let mut simple =
            |mode: u32, params: &[[f32; 4]], aux: Option<&Texture>, lut: &[[f32; 3]]| {
                let dst = self.acquire("ephekta-post", size)?;
                self.encode_post_pass(
                    encoder,
                    &dst,
                    size,
                    working.texture(),
                    aux.unwrap_or_else(|| working.texture()),
                    params,
                    lut,
                    mode,
                )?;
                Ok(dst)
            };
        match effect {
            Effect::GaussianBlur { sigma } => {
                let tmp = simple(0, &[[*sigma, 0.0, 0.0, 0.0]], None, &[])?;
                let dst = self.acquire("ephekta-post", size)?;
                self.encode_post_pass(
                    encoder,
                    &dst,
                    size,
                    tmp.texture(),
                    tmp.texture(),
                    &[[*sigma, 0.0, 0.0, 0.0]],
                    &[],
                    1,
                )?;
                Ok(dst)
            }
            Effect::RadialBlur {
                center,
                strength,
                samples,
            } => simple(
                2,
                &[[center[0], center[1], *strength, *samples as f32]],
                None,
                &[],
            ),
            Effect::DirectionalBlur {
                angle,
                length,
                samples,
            } => simple(
                3,
                &[[angle.cos(), angle.sin(), *length, *samples as f32]],
                None,
                &[],
            ),
            Effect::ChromaticAberration { amount } => {
                simple(4, &[[*amount, 0.0, 0.0, 0.0]], None, &[])
            }
            Effect::Displacement { map, scale } => {
                simple(5, &[[*scale, 0.0, 0.0, 0.0]], Some(map), &[])
            }
            Effect::Grade {
                lift,
                gamma,
                gain,
                saturation,
            } => simple(
                6,
                &[
                    [lift[0], lift[1], lift[2], 0.0],
                    [gamma[0], gamma[1], gamma[2], 0.0],
                    [gain[0], gain[1], gain[2], 0.0],
                    [*saturation, 0.0, 0.0, 0.0],
                ],
                None,
                &[],
            ),
            Effect::Curves { rgb } => simple(7, rgb, None, &[]),
            Effect::Hsl {
                hue_shift,
                saturation,
                lightness,
                hue_center,
                hue_width,
            } => simple(
                8,
                &[
                    [*hue_shift, *saturation, *lightness, 0.0],
                    [*hue_center, *hue_width, 0.0, 0.0],
                ],
                None,
                &[],
            ),
            Effect::Lut3d {
                size: lut_size,
                data,
            } => simple(9, &[[*lut_size as f32, 0.0, 0.0, 0.0]], None, data),
            Effect::DepthOfField {
                depth,
                focus_depth,
                aperture,
                max_radius,
                blades,
            } => simple(
                13,
                &[[*focus_depth, *aperture, *max_radius, *blades as f32]],
                Some(depth),
                &[],
            ),
            Effect::MotionBlur {
                velocity,
                shutter,
                samples,
            } => simple(
                14,
                &[[*shutter, *samples as f32, 0.0, 0.0]],
                Some(velocity),
                &[],
            ),
            Effect::Bloom {
                threshold,
                knee,
                strength,
                levels,
            } => {
                let extract = simple(10, &[[*threshold, *knee, 0.0, 0.0]], None, &[])?;
                let mut chain: Vec<(SharedTexture, [u32; 2])> = vec![(extract, size)];
                let mut cur_size = size;
                for _ in 0..*levels {
                    let next = [cur_size[0].div_ceil(2), cur_size[1].div_ceil(2)];
                    if next == [1, 1] && cur_size == [1, 1] {
                        break;
                    }
                    let dst = self.acquire("ephekta-bloom-down", next)?;
                    let (prev, _) = chain.last().ok_or(Error::InvalidEffect)?;
                    self.encode_post_pass(
                        encoder,
                        &dst,
                        next,
                        prev.texture(),
                        prev.texture(),
                        &[[0.0; 4]],
                        &[],
                        11,
                    )?;
                    chain.push((dst, next));
                    cur_size = next;
                }
                // Upsample-accumulate from the smallest level upward.
                let mut acc = chain.pop().ok_or(Error::InvalidEffect)?;
                while let Some((level, level_size)) = chain.pop() {
                    let dst = self.acquire("ephekta-bloom-up", level_size)?;
                    self.encode_post_pass(
                        encoder,
                        &dst,
                        level_size,
                        level.texture(),
                        acc.0.texture(),
                        &[[1.0, 0.0, 0.0, 0.0]],
                        &[],
                        12,
                    )?;
                    acc = (dst, level_size);
                }
                let dst = self.acquire("ephekta-post", size)?;
                self.encode_post_pass(
                    encoder,
                    &dst,
                    size,
                    working.texture(),
                    acc.0.texture(),
                    &[[*strength, 0.0, 0.0, 0.0]],
                    &[],
                    12,
                )?;
                Ok(dst)
            }
        }
    }

    /// Record a lighting scene: visibility buffer, deferred shading,
    /// soft shadows, reflection/refraction, SVGF denoising. Applied
    /// at this point in the recording order.
    ///
    /// # Errors
    ///
    /// Invalid quad/light/options, or more than 8 lights.
    pub fn lighting(
        &mut self,
        quads: &[LitQuad],
        lights: &[Light],
        options: LightingOptions,
    ) -> Result<()> {
        options.validate()?;
        if lights.len() > 8 {
            return Err(Error::InvalidLighting);
        }
        for quad in quads {
            quad.validate()?;
        }
        for light in lights {
            light.validate()?;
        }
        self.ops.push(FrameOp::Lighting(lighting::LightingScene {
            quads: quads.to_vec(),
            lights: lights.to_vec(),
            options,
        }));
        self.graph.push(Pass::Lighting);
        Ok(())
    }

    fn packed_buffer(&self, label: &'static str, lanes: &[[f32; 4]]) -> Result<ngpu::api::Buffer> {
        let buffer = self.storage_buffer(label, (lanes.len().max(1) * 16) as u64, 16)?;
        let mut raw = Vec::with_capacity(lanes.len().max(1) * 16);
        for lane in lanes {
            for v in lane {
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        if raw.is_empty() {
            raw.resize(16, 0);
        }
        self.fx.queue.write_buffer(&buffer, 0, &raw)?;
        Ok(buffer)
    }

    #[expect(clippy::too_many_lines)]
    fn encode_lighting(
        &self,
        encoder: &mut ngpu::api::CommandEncoder,
        working: SharedTexture,
        scene: &lighting::LightingScene,
    ) -> Result<SharedTexture> {
        let [w, h] = [working.texture().width(), working.texture().height()];
        if scene.quads.is_empty() {
            return Ok(working);
        }
        let quad_lanes: Vec<[f32; 4]> = scene
            .quads
            .iter()
            .flat_map(lighting::LitQuad::pack)
            .collect();
        let light_lanes: Vec<[f32; 4]> = scene
            .lights
            .iter()
            .flat_map(lighting::Light::pack)
            .collect();
        let quads_buf = self.packed_buffer("ephekta-lit-quads", &quad_lanes)?;
        let lights_buf = self.packed_buffer("ephekta-lights", &light_lanes)?;
        let params_buf = self.packed_buffer(
            "ephekta-light-params",
            &[
                [
                    scene.options.ambient[0],
                    scene.options.ambient[1],
                    scene.options.ambient[2],
                    0.0,
                ],
                [
                    scene.options.environment[0],
                    scene.options.environment[1],
                    scene.options.environment[2],
                    0.0,
                ],
                [scene.options.gi_strength, 0.0, 0.0, 0.0],
            ],
        )?;
        let quad_count = u32::try_from(scene.quads.len()).map_err(|_| Error::InvalidLighting)?;
        let light_count = u32::try_from(scene.lights.len()).map_err(|_| Error::InvalidLighting)?;
        let samples = scene.options.shadow_samples.clamp(1, 64);

        let vis = self.acquire("ephekta-visibility", [w, h])?;
        {
            self.note_pass();
            let mut pass = encoder.begin_compute_pass(Some("ephekta-lighting"));
            pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::LightVisibility)?);
            pass.set_bindings(
                &[
                    vis.texture()
                        .bindless_id(ResourceAccess::Write, 0)
                        .ok_or(Error::MissingBindlessId("visibility"))?,
                    Self::buffer_id(&quads_buf, ResourceAccess::Read, "lit quads")?,
                ],
                &[w, h, quad_count],
            );
            pass.declare_uses(&[
                ResourceUse::texture(vis.texture(), Access::WRITE),
                ResourceUse::buffer(&quads_buf, Access::READ),
            ]);
            self.note_dispatch(w.div_ceil(16), h.div_ceil(16), 1);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }

        let shaded = self.acquire("ephekta-shaded", [w, h])?;
        let shade_ids = [
            shaded
                .texture()
                .bindless_id(ResourceAccess::Write, 0)
                .ok_or(Error::MissingBindlessId("shaded"))?,
            vis.texture()
                .bindless_id(ResourceAccess::Read, 0)
                .ok_or(Error::MissingBindlessId("visibility"))?,
            working
                .texture()
                .bindless_id(ResourceAccess::Read, 0)
                .ok_or(Error::MissingBindlessId("working"))?,
            Self::buffer_id(&quads_buf, ResourceAccess::Read, "lit quads")?,
            Self::buffer_id(&lights_buf, ResourceAccess::Read, "lights")?,
            Self::buffer_id(&params_buf, ResourceAccess::Read, "light params")?,
        ];
        let shade_uses = [
            ResourceUse::texture(shaded.texture(), Access::WRITE),
            ResourceUse::texture(vis.texture(), Access::READ | Access::SAMPLED),
            ResourceUse::texture(working.texture(), Access::READ | Access::SAMPLED),
            ResourceUse::buffer(&quads_buf, Access::READ),
            ResourceUse::buffer(&lights_buf, Access::READ),
            ResourceUse::buffer(&params_buf, Access::READ),
        ];
        match scene.options.shadow_mode {
            ShadowMode::Analytic => {
                self.note_pass();
                let mut pass = encoder.begin_compute_pass(Some("ephekta-shade"));
                pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::LightShade)?);
                pass.set_bindings(&shade_ids, &[w, h, quad_count, light_count, samples]);
                pass.declare_uses(&shade_uses);
                self.note_dispatch(w.div_ceil(16), h.div_ceil(16), 1);
                pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
            }
            ShadowMode::RayQuery => {
                // Compile (first use only) before encoding the AS
                // builds, so a shader failure leaves the encoder
                // untouched.
                let pipeline = self.fx.pipelines.get(PipelineKind::LightShadeRt)?;
                let tlas = self.build_tlas(encoder, scene)?;
                let tlas_id = tlas.bindless_id().ok_or(Error::MissingBindlessId("tlas"))?;
                let mut ids = vec![tlas_id];
                ids.extend_from_slice(&shade_ids);
                self.note_pass();
                let mut pass = encoder.begin_compute_pass(Some("ephekta-shade-rt"));
                pass.set_pipeline(&pipeline);
                pass.set_bindings(&ids, &[w, h, quad_count, light_count, samples]);
                pass.declare_uses(&shade_uses);
                self.note_dispatch(w.div_ceil(16), h.div_ceil(16), 1);
                pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
                // Keep the TLAS alive until submit: leak into history
                // slot is wrong; instead retain via a thread-local is
                // also wrong. The encoder retains accel builds, and
                // the TLAS keeps its BLASes; dropping our handle here
                // defers GPU teardown until in-flight work retires
                // (ngpu deferred destroy), so this is safe.
                drop(tlas);
            }
        }

        // SVGF: temporal accumulation, then a-trous iterations.
        let mut current = shaded;
        if scene.options.temporal_alpha < 1.0
            && let Some((history, history_vis, history_size)) = self.fx.history.borrow_mut().take()
            && history_size == [w, h]
        {
            let dst = self.acquire("ephekta-temporal", [w, h])?;
            self.note_pass();
            let mut pass = encoder.begin_compute_pass(Some("ephekta-temporal"));
            pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::LightTemporal)?);
            pass.set_bindings(
                &[
                    dst.texture()
                        .bindless_id(ResourceAccess::Write, 0)
                        .ok_or(Error::MissingBindlessId("temporal"))?,
                    current
                        .texture()
                        .bindless_id(ResourceAccess::Read, 0)
                        .ok_or(Error::MissingBindlessId("shaded"))?,
                    history
                        .texture()
                        .bindless_id(ResourceAccess::Read, 0)
                        .ok_or(Error::MissingBindlessId("history"))?,
                    vis.texture()
                        .bindless_id(ResourceAccess::Read, 0)
                        .ok_or(Error::MissingBindlessId("visibility"))?,
                    history_vis
                        .texture()
                        .bindless_id(ResourceAccess::Read, 0)
                        .ok_or(Error::MissingBindlessId("history vis"))?,
                ],
                &[w, h, scene.options.temporal_alpha.to_bits()],
            );
            pass.declare_uses(&[
                ResourceUse::texture(dst.texture(), Access::WRITE),
                ResourceUse::texture(current.texture(), Access::READ | Access::SAMPLED),
                ResourceUse::texture(history.texture(), Access::READ | Access::SAMPLED),
                ResourceUse::texture(vis.texture(), Access::READ | Access::SAMPLED),
                ResourceUse::texture(history_vis.texture(), Access::READ | Access::SAMPLED),
            ]);
            self.note_dispatch(w.div_ceil(16), h.div_ceil(16), 1);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
            current = dst;
        }
        for iteration in 0..scene.options.denoise_iterations {
            let dst = self.acquire("ephekta-atrous", [w, h])?;
            self.note_pass();
            let mut pass = encoder.begin_compute_pass(Some("ephekta-atrous"));
            pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::LightAtrous)?);
            pass.set_bindings(
                &[
                    dst.texture()
                        .bindless_id(ResourceAccess::Write, 0)
                        .ok_or(Error::MissingBindlessId("atrous"))?,
                    current
                        .texture()
                        .bindless_id(ResourceAccess::Read, 0)
                        .ok_or(Error::MissingBindlessId("shaded"))?,
                    vis.texture()
                        .bindless_id(ResourceAccess::Read, 0)
                        .ok_or(Error::MissingBindlessId("visibility"))?,
                ],
                &[w, h, 1u32 << iteration],
            );
            pass.declare_uses(&[
                ResourceUse::texture(dst.texture(), Access::WRITE),
                ResourceUse::texture(current.texture(), Access::READ | Access::SAMPLED),
                ResourceUse::texture(vis.texture(), Access::READ | Access::SAMPLED),
            ]);
            self.note_dispatch(w.div_ceil(16), h.div_ceil(16), 1);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
            current = dst;
        }
        // Retain the denoised texture itself (and this frame's
        // visibility) as next frame's history under shared
        // ownership, and return the same texture as the working
        // image: no copy pass. A later in-place operation in this
        // frame copy-on-writes first (`ensure_unique_working`), so
        // the retained history is never mutated. Next frame's
        // temporal pass reads this texture while writing its own
        // accumulation target, ping-ponging through the pool.
        *self.fx.history.borrow_mut() = Some((Arc::clone(&current), Arc::clone(&vis), [w, h]));
        Ok(current)
    }

    fn build_tlas(
        &self,
        encoder: &mut ngpu::api::CommandEncoder,
        scene: &lighting::LightingScene,
    ) -> Result<ngpu::api::AccelerationStructure> {
        use ngpu::api::{
            AccelBuild, AccelInstance, BufferFlags, BufferInitDesc, BufferKind, RuntimeFeatures,
        };
        if !self
            .fx
            .device
            .runtime()
            .capabilities()
            .features
            .contains(RuntimeFeatures::RAY_QUERY)
        {
            return Err(Error::RayQueryUnsupported);
        }
        // Unit quad in the z=0 plane, scaled/rotated per instance.
        let positions: [[f32; 3]; 6] = [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ];
        let mut raw = Vec::with_capacity(72);
        for p in positions {
            for v in p {
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        let vertices = self.fx.device.create_buffer_init(&BufferInitDesc {
            label: Some("ephekta-quad-vertices"),
            contents: &raw,
            kind: BufferKind::Scattered,
            element_stride: Some(12),
            flags: BufferFlags::ACCEL_INPUT,
        })?;
        let blas = self.fx.device.create_blas(2, 6, 12)?;
        let count = u32::try_from(scene.quads.len()).map_err(|_| Error::InvalidLighting)?;
        let tlas = self.fx.device.create_tlas(count)?;
        encoder.build_acceleration_structure(&AccelBuild::Blas {
            dest: &blas,
            vertex_buffer: &vertices,
            vertex_offset: 0,
            vertex_count: 6,
            vertex_stride: 12,
            index_buffer: None,
            index_offset: 0,
            index_count: 0,
        });
        let instances: Vec<AccelInstance<'_>> = scene
            .quads
            .iter()
            .enumerate()
            .map(|(i, q)| {
                let (c, s) = (q.rotation.cos(), q.rotation.sin());
                AccelInstance {
                    blas: &blas,
                    transform: [
                        c * q.half_size[0],
                        -s * q.half_size[1],
                        0.0,
                        q.center[0],
                        s * q.half_size[0],
                        c * q.half_size[1],
                        0.0,
                        q.center[1],
                        0.0,
                        0.0,
                        1.0,
                        q.center[2],
                    ],
                    mask: 0xFF,
                    custom_index: u32::try_from(i).unwrap_or(0),
                }
            })
            .collect();
        encoder.build_acceleration_structure(&AccelBuild::Tlas {
            dest: &tlas,
            instances: &instances,
        });
        Ok(tlas)
    }

    #[must_use]
    pub const fn layer_count(&self) -> usize {
        self.layers_recorded
    }

    /// One temporal-shader pass: mode 0 TAA resolve, mode 1 upscale.
    #[expect(clippy::too_many_arguments)]
    fn encode_temporal(
        &self,
        encoder: &mut ngpu::api::CommandEncoder,
        dst: &SharedTexture,
        dst_size: [u32; 2],
        src: &Texture,
        history: &Texture,
        mode: u32,
        alpha: f32,
        sharpness: f32,
    ) -> Result<()> {
        self.note_pass();
        let mut pass = encoder.begin_compute_pass(Some("ephekta-temporal"));
        pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::Temporal)?);
        pass.set_bindings(
            &[
                dst.texture()
                    .bindless_id(ResourceAccess::Write, 0)
                    .ok_or(Error::MissingBindlessId("temporal dst"))?,
                src.bindless_id(ResourceAccess::Read, 0)
                    .ok_or(Error::MissingBindlessId("temporal src"))?,
                history
                    .bindless_id(ResourceAccess::Read, 0)
                    .ok_or(Error::MissingBindlessId("temporal history"))?,
            ],
            &[
                dst_size[0],
                dst_size[1],
                src.width(),
                src.height(),
                mode,
                alpha.to_bits(),
                sharpness.to_bits(),
            ],
        );
        pass.declare_uses(&[
            ResourceUse::texture(dst.texture(), Access::WRITE),
            ResourceUse::texture(src, Access::READ | Access::SAMPLED),
            ResourceUse::texture(history, Access::READ | Access::SAMPLED),
        ]);
        self.note_dispatch(dst_size[0].div_ceil(16), dst_size[1].div_ceil(16), 1);
        pass.dispatch_workgroups(dst_size[0].div_ceil(16), dst_size[1].div_ceil(16), 1);
        Ok(())
    }

    fn encode_output(
        &mut self,
        encoder: &mut ngpu::api::CommandEncoder,
        working: &SharedTexture,
        working_read_id: ngpu::api::BindlessId,
        size: [u32; 2],
    ) -> Result<SharedTexture> {
        let out = self.acquire("ephekta-output", size)?;
        self.encode_output_to(encoder, working, working_read_id, out.texture(), size)?;
        Ok(out)
    }

    /// Output conversion pass into a caller-owned texture. Also used
    /// for `Output::Linear` (shader code 3, passthrough) when the
    /// destination is not the pooled working texture itself.
    fn encode_output_to(
        &mut self,
        encoder: &mut ngpu::api::CommandEncoder,
        working: &SharedTexture,
        working_read_id: ngpu::api::BindlessId,
        target: &Texture,
        size: [u32; 2],
    ) -> Result<()> {
        let [w, h] = size;
        self.graph.push(Pass::Output);
        let out_id = target
            .bindless_id(ResourceAccess::Write, 0)
            .ok_or(Error::MissingBindlessId("output"))?;
        self.note_pass();
        let mut pass = encoder.begin_compute_pass(Some("ephekta-output"));
        pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::Output)?);
        let words = [
            w,
            h,
            match self.desc.output {
                Output::SdrSrgb => 0,
                Output::HdrPq => 1,
                Output::HdrHlg => 2,
                Output::Linear => 3,
                Output::SdrBt709 => 4,
                Output::SdrSrgbLimited => 5,
                Output::SdrBt709Limited => 6,
            },
            match self.desc.tone_map.resolve(self.desc.output) {
                ToneMap::Aces => 0,
                ToneMap::AgX => 1,
                ToneMap::Auto | ToneMap::None => 2,
            },
            match self.desc.working {
                WorkingSpace::Linear709 => 0,
                WorkingSpace::Linear2020 => 1,
            },
        ];
        pass.set_bindings(&[out_id, working_read_id], &words);
        pass.declare_uses(&[
            ResourceUse::texture(target, Access::WRITE),
            ResourceUse::texture(working.texture(), Access::READ | Access::SAMPLED),
        ]);
        self.note_dispatch(w.div_ceil(16), h.div_ceil(16), 1);
        pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        Ok(())
    }

    /// Planar encode passes: one dispatch per plane into `planes`.
    fn encode_planar(
        &mut self,
        encoder: &mut ngpu::api::CommandEncoder,
        working: &SharedTexture,
        working_read_id: ngpu::api::BindlessId,
        desc: PlanarOutputDesc,
        planes: &[Texture],
        size: [u32; 2],
    ) -> Result<()> {
        self.graph.push(Pass::Output);
        let tonemap = match self.desc.tone_map {
            ToneMap::Aces => 0,
            ToneMap::AgX => 1,
            ToneMap::None => 2,
            ToneMap::Auto => match desc.meta.transfer {
                Transfer::Bt709 | Transfer::Srgb => 0,
                _ => 2,
            },
        };
        for (index, plane) in planes.iter().enumerate() {
            let words = [
                plane.width(),
                plane.height(),
                size[0],
                size[1],
                planar_plane_mode(desc.format, index, plane.format()),
                matrix_code(desc.meta.matrix),
                match desc.meta.range {
                    Range::Limited => 0,
                    Range::Full => 1,
                },
                transfer_code(desc.meta.transfer),
                primaries_code(desc.meta.primaries),
                match self.desc.working {
                    WorkingSpace::Linear709 => 0,
                    WorkingSpace::Linear2020 => 1,
                },
                tonemap,
                chroma_siting_code(desc.meta.chroma_siting),
                desc.bits(),
            ];
            let params =
                self.storage_buffer("ephekta-planar-params", (words.len() * 4) as u64, 4)?;
            let mut raw = Vec::with_capacity(words.len() * 4);
            for word in words {
                raw.extend_from_slice(&word.to_le_bytes());
            }
            self.fx.queue.write_buffer(&params, 0, &raw)?;
            let plane_id = plane
                .bindless_id(ResourceAccess::Write, 0)
                .ok_or(Error::MissingBindlessId("planar plane"))?;
            let params_id = Self::buffer_id(&params, ResourceAccess::Read, "planar params")?;
            self.note_pass();
            let mut pass = encoder.begin_compute_pass(Some("ephekta-planar"));
            pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::Planar)?);
            pass.set_bindings(&[plane_id, working_read_id, params_id], &[]);
            pass.declare_uses(&[
                ResourceUse::texture(plane, Access::WRITE),
                ResourceUse::texture(working.texture(), Access::READ | Access::SAMPLED),
                ResourceUse::buffer(&params, Access::READ),
            ]);
            self.note_dispatch(plane.width().div_ceil(16), plane.height().div_ceil(16), 1);
            pass.dispatch_workgroups(plane.width().div_ceil(16), plane.height().div_ceil(16), 1);
        }
        Ok(())
    }

    /// Scratch buffer of at least `bytes`, reused from the pool when a
    /// completed entry fits (best fit, same element stride); otherwise
    /// newly created. Either way it is held by this frame until submit
    /// and then returned to the pool tagged with the frame's fence, so
    /// buffers are never shared between passes of one frame nor reused
    /// while an earlier frame may still read them.
    fn storage_buffer(&self, label: &'static str, bytes: u64, stride: u32) -> Result<Buffer> {
        let bytes = bytes.max(16);
        let reused = {
            let mut pool = self.fx.scratch_pool.borrow_mut();
            let best = pool
                .iter()
                .enumerate()
                .filter(|(_, entry)| {
                    entry.stride == stride
                        && entry.buffer.size() >= bytes
                        && entry
                            .last_use
                            .is_none_or(|fence| self.fx.queue.is_complete(fence))
                })
                .min_by_key(|(_, entry)| entry.buffer.size())
                .map(|(index, _)| index);
            best.map(|index| pool.swap_remove(index).buffer)
        };
        let (buffer, created) = match reused {
            Some(buffer) => (buffer, false),
            None => (
                self.fx.device.create_buffer(&BufferDesc {
                    label: Some(label),
                    size: bytes,
                    kind: BufferKind::Scattered,
                    element_stride: Some(stride),
                    flags: BufferFlags::COPY_SRC,
                })?,
                true,
            ),
        };
        {
            let mut stats = self.stats.borrow_mut();
            stats.scratch_buffers += 1;
            if created {
                stats.scratch_buffers_created += 1;
            } else {
                stats.scratch_buffers_reused += 1;
            }
            stats.scratch_bytes += buffer.size();
        }
        self.scratch.borrow_mut().push(ScratchBuffer {
            buffer: buffer.clone(),
            stride,
            last_use: None,
        });
        Ok(buffer)
    }

    /// Return this frame's scratch buffers to the pool after submit,
    /// tagged with `fence` so reuse waits for GPU completion.
    fn release_scratch(&self, fence: SubmissionIndex) {
        let mut pool = self.fx.scratch_pool.borrow_mut();
        for mut entry in self.scratch.borrow_mut().drain(..) {
            entry.last_use = Some(fence);
            pool.push(entry);
        }
        // Evict the largest entries past the retained-bytes budget.
        while pool.iter().map(|entry| entry.buffer.size()).sum::<u64>() > SCRATCH_POOL_BUDGET {
            let Some(largest) = pool
                .iter()
                .enumerate()
                .max_by_key(|(_, entry)| entry.buffer.size())
                .map(|(index, _)| index)
            else {
                break;
            };
            pool.swap_remove(largest);
        }
    }

    fn buffer_id(
        buffer: &ngpu::api::Buffer,
        access: ResourceAccess,
        label: &'static str,
    ) -> Result<ngpu::api::BindlessId> {
        buffer
            .bindless_id(access)
            .ok_or(Error::MissingBindlessId(label))
    }

    #[expect(clippy::too_many_lines)]
    fn encode_geometry(
        &self,
        encoder: &mut ngpu::api::CommandEncoder,
        working: &SharedTexture,
        batch: &geometry::InstanceBatch,
    ) -> Result<()> {
        let [w, h] = [working.texture().width(), working.texture().height()];
        let count = u32::try_from(batch.instances.len()).map_err(|_| Error::InvalidInstance)?;
        if count == 0 {
            return Ok(());
        }
        let tiles_x = w / 16 + 1;
        let tiles_y = h / 16 + 1;
        let tiles = tiles_x * tiles_y;
        let capacity = (u64::from(count) * 64).min(16 * 1024 * 1024);
        let capacity_u32 = u32::try_from(capacity).unwrap_or(u32::MAX);

        let instances = self.storage_buffer("ephekta-instances", u64::from(count) * 80, 16)?;
        let mut packed = Vec::with_capacity(batch.instances.len() * 80);
        for instance in &batch.instances {
            for lane in instance.pack() {
                for value in lane {
                    packed.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        self.fx.queue.write_buffer(&instances, 0, &packed)?;
        let visible = self.storage_buffer("ephekta-visible", u64::from(count) * 4, 4)?;
        let counter = self.storage_buffer("ephekta-counter", 4, 4)?;
        let tile_count = self.storage_buffer("ephekta-tile-count", u64::from(tiles) * 4, 4)?;
        let tile_start = self.storage_buffer("ephekta-tile-start", u64::from(tiles) * 4, 4)?;
        let tile_list = self.storage_buffer("ephekta-tile-list", capacity * 4, 4)?;
        let accum = self.acquire("ephekta-oit-accum", [w, h])?;
        let reveal = self.acquire("ephekta-oit-reveal", [w, h])?;

        let inst_id = Self::buffer_id(&instances, ResourceAccess::Read, "instances")?;
        let vis_id = Self::buffer_id(&visible, ResourceAccess::ReadWrite, "visible")?;
        let counter_id = Self::buffer_id(&counter, ResourceAccess::ReadWrite, "counter")?;
        let count_id = Self::buffer_id(&tile_count, ResourceAccess::ReadWrite, "tile count")?;
        let start_id = Self::buffer_id(&tile_start, ResourceAccess::ReadWrite, "tile start")?;
        let list_id = Self::buffer_id(&tile_list, ResourceAccess::ReadWrite, "tile list")?;
        let groups = count.div_ceil(64);

        encoder.clear_buffer(&counter, 0, None);
        encoder.clear_buffer(&tile_count, 0, None);
        {
            self.note_pass();
            let mut pass = encoder.begin_compute_pass(Some("ephekta-geom"));
            pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::GeomCull)?);
            pass.set_bindings(&[inst_id, vis_id, counter_id], &[count, w, h]);
            pass.declare_uses(&[
                ResourceUse::buffer(&instances, Access::READ),
                ResourceUse::buffer(&visible, Access::WRITE),
                ResourceUse::buffer(&counter, Access::READ | Access::WRITE),
            ]);
            self.note_dispatch(groups, 1, 1);
            pass.dispatch_workgroups(groups, 1, 1);

            pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::GeomBinCount)?);
            pass.set_bindings(&[inst_id, vis_id, counter_id, count_id], &[count, w, h]);
            pass.declare_uses(&[
                ResourceUse::buffer(&instances, Access::READ),
                ResourceUse::buffer(&visible, Access::READ),
                ResourceUse::buffer(&counter, Access::READ),
                ResourceUse::buffer(&tile_count, Access::READ | Access::WRITE),
            ]);
            self.note_dispatch(groups, 1, 1);
            pass.dispatch_workgroups(groups, 1, 1);

            pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::GeomScan)?);
            pass.set_bindings(&[count_id, start_id], &[tiles]);
            pass.declare_uses(&[
                ResourceUse::buffer(&tile_count, Access::READ | Access::WRITE),
                ResourceUse::buffer(&tile_start, Access::WRITE),
            ]);
            self.note_dispatch(1, 1, 1);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::GeomBinFill)?);
            pass.set_bindings(
                &[inst_id, vis_id, counter_id, count_id, start_id, list_id],
                &[count, w, h, capacity_u32],
            );
            pass.declare_uses(&[
                ResourceUse::buffer(&instances, Access::READ),
                ResourceUse::buffer(&visible, Access::READ),
                ResourceUse::buffer(&counter, Access::READ),
                ResourceUse::buffer(&tile_count, Access::READ | Access::WRITE),
                ResourceUse::buffer(&tile_start, Access::READ),
                ResourceUse::buffer(&tile_list, Access::WRITE),
            ]);
            self.note_dispatch(groups, 1, 1);
            pass.dispatch_workgroups(groups, 1, 1);

            let atlas = batch.atlas.as_ref().unwrap_or_else(|| working.texture());
            let atlas_id = atlas
                .bindless_id(ResourceAccess::Read, 0)
                .ok_or(Error::MissingBindlessId("atlas"))?;
            pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::GeomRaster)?);
            pass.set_bindings(
                &[
                    accum
                        .texture()
                        .bindless_id(ResourceAccess::Write, 0)
                        .ok_or(Error::MissingBindlessId("accum"))?,
                    reveal
                        .texture()
                        .bindless_id(ResourceAccess::Write, 0)
                        .ok_or(Error::MissingBindlessId("reveal"))?,
                    inst_id,
                    count_id,
                    start_id,
                    list_id,
                    atlas_id,
                ],
                &[w, h, capacity_u32, atlas.width(), atlas.height()],
            );
            pass.declare_uses(&[
                ResourceUse::texture(accum.texture(), Access::WRITE),
                ResourceUse::texture(reveal.texture(), Access::WRITE),
                ResourceUse::buffer(&instances, Access::READ),
                ResourceUse::buffer(&tile_count, Access::READ),
                ResourceUse::buffer(&tile_start, Access::READ),
                ResourceUse::buffer(&tile_list, Access::READ),
                ResourceUse::texture(atlas, Access::READ | Access::SAMPLED),
            ]);
            self.note_dispatch(w.div_ceil(16), h.div_ceil(16), 1);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);

            pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::GeomResolve)?);
            pass.set_bindings(
                &[
                    working
                        .texture()
                        .bindless_id(ResourceAccess::Write, 0)
                        .ok_or(Error::MissingBindlessId("working"))?,
                    accum
                        .texture()
                        .bindless_id(ResourceAccess::Read, 0)
                        .ok_or(Error::MissingBindlessId("accum"))?,
                    reveal
                        .texture()
                        .bindless_id(ResourceAccess::Read, 0)
                        .ok_or(Error::MissingBindlessId("reveal"))?,
                ],
                &[w, h],
            );
            pass.declare_uses(&[
                ResourceUse::texture(working.texture(), Access::READ | Access::WRITE),
                ResourceUse::texture(accum.texture(), Access::READ | Access::SAMPLED),
                ResourceUse::texture(reveal.texture(), Access::READ | Access::SAMPLED),
            ]);
            self.note_dispatch(w.div_ceil(16), h.div_ceil(16), 1);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }
        Ok(())
    }

    /// Size of the finished frame: the upscale target when recorded,
    /// otherwise the frame size.
    const fn final_size(&self) -> [u32; 2] {
        self.current_size
    }

    /// Finish the frame: clear, execute recorded operations in
    /// recording order, convert to the
    /// output space, submit, and return the output texture with its
    /// metadata and completion fence. This does **not** wait for the GPU:
    /// several frames may be in flight at once (preview + export, or
    /// frame pipelining). Work submitted later on the same queue is
    /// ordered after this frame, so [`OutputFrame::read_pixels`] and the
    /// next [`Ephekta::begin`] are safe without waiting; before handing
    /// the texture to another queue, device, or external consumer, wait
    /// on [`OutputFrame::fence`] ([`OutputFrame::wait_timeout`]) or poll
    /// [`OutputFrame::is_complete`]. Use [`Frame::finish_and_wait`] for
    /// the synchronous behavior, or [`Frame::finish_to`] to write into a
    /// caller-owned texture instead of the pooled output.
    ///
    /// # Errors
    ///
    /// Pool exhaustion, missing bindless id, submit failure, or —
    /// on first use of a phase — shader compilation / pipeline
    /// creation failure for that phase's pipeline (pipelines are
    /// lazy; see [`PipelineCache`]).
    pub fn finish(self) -> Result<OutputFrame> {
        let finished = self.finish_impl(None)?;
        // finish_impl without a target always returns the pooled
        // output texture; the error arm is unreachable by construction.
        finished.texture.map_or_else(
            || Err(Error::MissingBindlessId("output")),
            |texture| {
                Ok(OutputFrame {
                    texture,
                    size: finished.size,
                    meta: finished.meta,
                    fence: finished.fence,
                    stats: finished.stats,
                })
            },
        )
    }

    /// Finish the frame into a caller-owned `target` texture (for
    /// example a present/swapchain-adjacent texture or an encoder
    /// input), submit, and return the output color metadata with the
    /// completion fence. Like [`Frame::finish`] this does **not** wait
    /// for the GPU: work submitted later on the same queue is ordered
    /// after this frame, but before handing `target` to another queue,
    /// device, or external consumer (present, encoder), wait on
    /// [`TargetFrame::fence`] ([`TargetFrame::wait_timeout`]) or poll
    /// [`TargetFrame::is_complete`]. Use [`Frame::finish_to_and_wait`]
    /// for the synchronous behavior.
    ///
    /// `target` must match the finished size (the upscale target when
    /// recorded, otherwise the frame size), have a single mip level,
    /// be `Direct` or `DirectInterpolated` (storage-writable), and use
    /// `Rgba16Float`, `Rgba32Float`, `Rgba8Unorm`, or `Bgra8Unorm`.
    /// sRGB formats are rejected: the output pass already encodes, so
    /// an sRGB view would encode twice. 8-bit targets clamp values to
    /// `0.0..=1.0`. For planar encoder formats (NV12/YUV420P/P010) use
    /// [`Frame::finish_to_planar`] or [`Frame::finish_planar`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOutputTarget`] for an unsuitable target
    /// (checked before any GPU work is encoded), otherwise as
    /// [`Frame::finish`].
    pub fn finish_to(self, target: &Texture) -> Result<TargetFrame> {
        validate_output_target(target, self.final_size())?;
        let finished = self.finish_impl(Some(target))?;
        Ok(TargetFrame {
            meta: finished.meta,
            fence: finished.fence,
            stats: finished.stats,
        })
    }

    /// [`Frame::finish_to`], then wait at most `timeout` for the GPU
    /// to complete it. The target is ready for any consumer on return.
    ///
    /// # Errors
    ///
    /// As [`Frame::finish_to`], plus timeout or device loss while
    /// waiting. On timeout the submission is not cancelled, but the
    /// result is not returned; prefer [`Frame::finish_to`] +
    /// [`TargetFrame::wait_timeout`] when a retryable wait is needed.
    pub fn finish_to_and_wait(self, target: &Texture, timeout: Duration) -> Result<TargetFrame> {
        let queue = self.fx.queue.clone();
        let out = self.finish_to(target)?;
        queue.wait_timeout(out.fence, timeout)?;
        Ok(out)
    }

    /// Finish the frame into newly allocated planar encoder planes
    /// (NV12/YUV420P/P010 per `desc`), submit, and return the planes
    /// with metadata and completion fence. Like [`Frame::finish`]
    /// this does **not** wait for the GPU; wait on
    /// [`PlanarOutputFrame::fence`] before handing the planes to
    /// another queue, device, or external consumer (encoder). Use
    /// [`Frame::finish_to_planar`] to write into caller-owned plane
    /// textures instead.
    ///
    /// The finished size must be even in both axes. Plane textures
    /// follow ngpu's video layout (NV12: `R8Unorm` + `Rg8Unorm`,
    /// YUV420P: `R8Unorm` x3, P010: `Rg8Unorm` + `Rgba8Unorm`
    /// holding raw 16-bit codes), are storage-writable and sampled,
    /// and can be read back with [`PlanarOutputFrame::read_planes`]
    /// or composited again as a layer through an uploaded
    /// [`PlanarVideoFrame`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOutputTarget`] for an odd finished size or an
    /// unsuitable `desc` (checked before any GPU work is encoded),
    /// otherwise as [`Frame::finish`].
    pub fn finish_planar(self, desc: PlanarOutputDesc) -> Result<PlanarOutputFrame> {
        desc.validate()?;
        validate_planar_size(self.final_size())?;
        let planes = planar_plane_layout(desc.format, self.final_size())
            .into_iter()
            .map(|(size, formats)| {
                // Packed-byte layout (first listed) for P010.
                let format = formats.first().copied().unwrap_or(TextureFormat::R8Unorm);
                Ok(self.fx.device.create_texture(&TextureDesc {
                    label: Some("ephekta-planar-plane"),
                    width: size[0],
                    height: size[1],
                    format,
                    kind: TextureKind::DirectInterpolated,
                    flags: TextureFlags::COPY_SRC,
                    mip_levels: 1,
                })?)
            })
            .collect::<Result<Vec<Texture>>>()?;
        let finished = self.finish_planar_impl(desc, &planes)?;
        Ok(PlanarOutputFrame {
            planes,
            format: desc.format,
            size: finished.size,
            meta: finished.meta,
            fence: finished.fence,
            stats: finished.stats,
        })
    }

    /// [`Frame::finish_planar`], then wait at most `timeout` for the
    /// GPU to complete it. The planes are ready for any consumer on
    /// return.
    ///
    /// # Errors
    ///
    /// As [`Frame::finish_planar`], plus timeout or device loss
    /// while waiting. On timeout the submission is not cancelled,
    /// but the result is not returned.
    pub fn finish_planar_and_wait(
        self,
        desc: PlanarOutputDesc,
        timeout: Duration,
    ) -> Result<PlanarOutputFrame> {
        let queue = self.fx.queue.clone();
        let out = self.finish_planar(desc)?;
        queue.wait_timeout(out.fence, timeout)?;
        Ok(out)
    }

    /// Finish the frame into caller-owned planar `planes` (for
    /// example encoder input textures), submit, and return the
    /// output color metadata with the completion fence. Like
    /// [`Frame::finish_to`] this does **not** wait for the GPU.
    ///
    /// `planes` must match `desc.format`'s layout at the finished
    /// size (which must be even in both axes): NV12 is `R8Unorm`
    /// (full) + `Rg8Unorm` (half), YUV420P is `R8Unorm` x3, P010 is
    /// either packed bytes (`Rg8Unorm` + `Rgba8Unorm`, raw 16-bit
    /// codes) or true 16-bit views (`R16Unorm` + `Rg16Unorm`, as an
    /// imported P010 image exposes). Every plane must have a single
    /// mip level and be `Direct` or `DirectInterpolated`
    /// (storage-writable); sampled-only planes such as
    /// [`PlanarVideoFrame`]'s cannot receive output.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOutputTarget`] for an unsuitable `desc`,
    /// size, or plane set (checked before any GPU work is encoded),
    /// otherwise as [`Frame::finish`].
    pub fn finish_to_planar(
        self,
        desc: PlanarOutputDesc,
        planes: &[Texture],
    ) -> Result<TargetFrame> {
        desc.validate()?;
        validate_planar_planes(desc.format, planes, self.final_size())?;
        let finished = self.finish_planar_impl(desc, planes)?;
        Ok(TargetFrame {
            meta: finished.meta,
            fence: finished.fence,
            stats: finished.stats,
        })
    }

    /// [`Frame::finish_to_planar`], then wait at most `timeout` for
    /// the GPU to complete it.
    ///
    /// # Errors
    ///
    /// As [`Frame::finish_to_planar`], plus timeout or device loss
    /// while waiting. On timeout the submission is not cancelled,
    /// but the result is not returned.
    pub fn finish_to_planar_and_wait(
        self,
        desc: PlanarOutputDesc,
        planes: &[Texture],
        timeout: Duration,
    ) -> Result<TargetFrame> {
        let queue = self.fx.queue.clone();
        let out = self.finish_to_planar(desc, planes)?;
        queue.wait_timeout(out.fence, timeout)?;
        Ok(out)
    }

    fn finish_planar_impl(
        mut self,
        desc: PlanarOutputDesc,
        planes: &[Texture],
    ) -> Result<Finished> {
        let started = Instant::now();
        let pipelines_before = self.fx.pipelines.created_count();
        let (mut encoder, working, working_read_id, final_size, _retained) = self.encode_ops()?;
        self.encode_planar(
            &mut encoder,
            &working,
            working_read_id,
            desc,
            planes,
            final_size,
        )?;
        let fence = self.fx.queue.submit([encoder.finish()?])?;
        self.release_scratch(fence);
        // Intermediates return to the pool before the snapshot, so
        // `pool.live_bytes` is what stays checked out (history and
        // caller-held outputs), not transient working textures.
        drop(working);
        let stats = self.finish_stats(started, pipelines_before);
        Ok(Finished {
            texture: None,
            size: final_size,
            meta: desc.meta.with_hdr(self.desc.hdr),
            fence,
            stats,
        })
    }

    /// Encode one layer composite into `working` (current size).
    /// The params buffer is retained by the caller until submit.
    #[expect(clippy::cast_precision_loss)]
    fn encode_layer(
        &self,
        encoder: &mut ngpu::api::CommandEncoder,
        working: &SharedTexture,
        layer: &LayerRecord,
        retained: &mut Vec<ngpu::api::Buffer>,
    ) -> Result<()> {
        let [w, h] = [working.texture().width(), working.texture().height()];
        let working_id = working
            .texture()
            .bindless_id(ResourceAccess::Write, 0)
            .ok_or(Error::MissingBindlessId("working"))?;
        // Dispatch only over the transformed crop rectangle's
        // AABB (clamped to the frame); a fully off-frame layer
        // encodes no pass at all.
        let crop_size = layer
            .transform
            .crop
            .map_or([layer.src_size[0] as f32, layer.src_size[1] as f32], |c| {
                c.size
            });
        let Some(rect) = layer_dispatch_rect(layer.transform, crop_size, [w, h]) else {
            return Ok(());
        };
        // Layer parameters (26 words) exceed ngpu's 8 push-constant
        // user slots, so each layer gets a params buffer (same
        // pattern as the post pass).
        let t = layer.transform;
        let crop = t.crop.unwrap_or(CropRect {
            origin: [0.0, 0.0],
            size: [layer.src_size[0] as f32, layer.src_size[1] as f32],
        });
        let words = [
            w,
            h,
            layer.src_size[0],
            layer.src_size[1],
            layer.mode,
            matrix_code(layer.meta.matrix),
            match layer.meta.range {
                Range::Limited => 0,
                Range::Full => 1,
            },
            transfer_code(layer.meta.transfer),
            primaries_code(layer.meta.primaries),
            match self.desc.working {
                WorkingSpace::Linear709 => 0,
                WorkingSpace::Linear2020 => 1,
            },
            layer.blend.code(),
            layer.opacity.to_bits(),
            t.translate[0].to_bits(),
            t.translate[1].to_bits(),
            t.scale[0].to_bits(),
            t.scale[1].to_bits(),
            t.rotation.to_bits(),
            t.anchor[0].to_bits(),
            t.anchor[1].to_bits(),
            crop.origin[0].to_bits(),
            crop.origin[1].to_bits(),
            crop.size[0].to_bits(),
            crop.size[1].to_bits(),
            chroma_siting_code(layer.meta.chroma_siting),
            rect[0],
            rect[1],
        ];
        let params =
            self.storage_buffer("ephekta-composite-params", (words.len() * 4) as u64, 4)?;
        let mut raw = Vec::with_capacity(words.len() * 4);
        for word in words {
            raw.extend_from_slice(&word.to_le_bytes());
        }
        self.fx.queue.write_buffer(&params, 0, &raw)?;
        let mut ids = [working_id; 5];
        for (slot, plane) in ids.iter_mut().skip(1).take(3).zip(&layer.planes) {
            *slot = plane
                .bindless_id(ResourceAccess::Read, 0)
                .ok_or(Error::MissingBindlessId("layer plane"))?;
        }
        ids[4] = Self::buffer_id(&params, ResourceAccess::Read, "composite params")?;
        self.note_pass();
        let mut pass = encoder.begin_compute_pass(Some("ephekta-composite"));
        pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::Composite)?);
        pass.set_bindings(&ids, &[]);
        let mut uses = vec![
            ResourceUse::texture(working.texture(), Access::READ | Access::WRITE),
            ResourceUse::buffer(&params, Access::READ),
        ];
        uses.extend(
            layer
                .planes
                .iter()
                .map(|plane| ResourceUse::texture(plane, Access::READ | Access::SAMPLED)),
        );
        pass.declare_uses(&uses);
        self.note_dispatch(rect[2].div_ceil(16), rect[3].div_ceil(16), 1);
        pass.dispatch_workgroups(rect[2].div_ceil(16), rect[3].div_ceil(16), 1);
        drop(pass);
        retained.push(params);
        Ok(())
    }

    /// TAA resolve at the current working size; retains the resolved
    /// image as next frame's history.
    fn encode_taa(
        &self,
        encoder: &mut ngpu::api::CommandEncoder,
        mut working: SharedTexture,
        options: TaaOptions,
    ) -> Result<SharedTexture> {
        let size = [working.texture().width(), working.texture().height()];
        let history = match self.fx.taa_history.borrow_mut().take() {
            Some((texture, history_size)) if history_size == size => Some(texture),
            _ => None,
        };
        if let Some(history) = history {
            let resolved = self.acquire("ephekta-taa", size)?;
            self.encode_temporal(
                encoder,
                &resolved,
                size,
                working.texture(),
                history.texture(),
                0,
                options.current_weight,
                0.0,
            )?;
            working = resolved;
        }
        // Retain the resolved texture itself as next frame's
        // history (shared ownership, no copy pass). A later
        // in-place operation in this frame copy-on-writes first
        // (`ensure_unique_working`), so the retained history is
        // never mutated.
        *self.fx.taa_history.borrow_mut() = Some((Arc::clone(&working), size));
        Ok(working)
    }

    /// Copy-on-write barrier before an in-place operation (layer
    /// composite, geometry resolve). When the working texture is
    /// shared with retained temporal history (TAA/SVGF retain the
    /// working texture itself instead of a copy), copy it to a
    /// fresh pooled texture first so the history is never mutated.
    /// In the common recording order (temporal/lighting last, or
    /// only out-of-place effects after them) the working texture is
    /// uniquely owned and no copy is encoded at all.
    fn ensure_unique_working(
        &self,
        encoder: &mut ngpu::api::CommandEncoder,
        working: &mut SharedTexture,
    ) -> Result<()> {
        if Arc::strong_count(working) > 1 {
            let size = [working.texture().width(), working.texture().height()];
            let copy = self.acquire("ephekta-working-copy", size)?;
            // Post mode 12 with scale 0 is an exact copy.
            self.encode_post_pass(
                encoder,
                &copy,
                size,
                working.texture(),
                working.texture(),
                &[[0.0; 4]],
                &[],
                12,
            )?;
            *working = copy;
        }
        Ok(())
    }

    /// Clear + execute recorded operations in recording order into
    /// the working texture. Returns the encoder (not yet submitted),
    /// the working texture, its read id, the final size, and params
    /// buffers that must stay alive until after submit.
    #[expect(clippy::type_complexity)]
    fn encode_ops(
        &mut self,
    ) -> Result<(
        ngpu::api::CommandEncoder,
        SharedTexture,
        ngpu::api::BindlessId,
        [u32; 2],
        Vec<Buffer>,
    )> {
        let [w, h] = self.desc.size;
        let mut working = self.acquire("ephekta-working", self.desc.size)?;
        let working_id = working
            .texture()
            .bindless_id(ResourceAccess::Write, 0)
            .ok_or(Error::MissingBindlessId("working"))?;

        let mut encoder = self.fx.device.create_command_encoder(Some("ephekta-frame"));
        {
            self.note_pass();
            let mut pass = encoder.begin_compute_pass(Some("ephekta-clear"));
            pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::Clear)?);
            pass.set_bindings(&[working_id], &[w, h]);
            pass.declare_uses(&[ResourceUse::texture(working.texture(), Access::WRITE)]);
            self.note_dispatch(w.div_ceil(16), h.div_ceil(16), 1);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }

        self.stats.borrow_mut().recorded_ops = self.ops.len();
        debug_assert!(
            self.graph
                .verify_recording_order(self.ops.iter().map(FrameOp::pass)),
            "recorded pass order does not match recorded operations"
        );

        // Execute in recording order. Params buffers stay alive
        // until after submit.
        let mut retained = Vec::new();
        for op in std::mem::take(&mut self.ops) {
            match op {
                FrameOp::Layer(layer) => {
                    self.ensure_unique_working(&mut encoder, &mut working)?;
                    self.encode_layer(&mut encoder, &working, &layer, &mut retained)?;
                }
                FrameOp::Instances(batch) => {
                    self.ensure_unique_working(&mut encoder, &mut working)?;
                    self.encode_geometry(&mut encoder, &working, &batch)?;
                }
                FrameOp::Lighting(scene) => {
                    working = self.encode_lighting(&mut encoder, working, &scene)?;
                }
                FrameOp::Effect(effect) => {
                    working = self.apply_effect(&mut encoder, working, &effect)?;
                }
                FrameOp::Taa(options) => {
                    working = self.encode_taa(&mut encoder, working, options)?;
                }
                FrameOp::Upscale(options) => {
                    let size = [working.texture().width(), working.texture().height()];
                    if options.target != size {
                        let dst = self.acquire("ephekta-upscale", options.target)?;
                        self.encode_temporal(
                            &mut encoder,
                            &dst,
                            options.target,
                            working.texture(),
                            working.texture(),
                            1,
                            1.0,
                            options.sharpness,
                        )?;
                        working = dst;
                    }
                }
            }
        }
        let final_size = [working.texture().width(), working.texture().height()];
        debug_assert_eq!(final_size, self.current_size);

        let working_read_id = working
            .texture()
            .bindless_id(ResourceAccess::Read, 0)
            .ok_or(Error::MissingBindlessId("working"))?;
        Ok((encoder, working, working_read_id, final_size, retained))
    }

    fn finish_impl(mut self, target: Option<&Texture>) -> Result<Finished> {
        let started = Instant::now();
        let pipelines_before = self.fx.pipelines.created_count();
        let (mut encoder, working, working_read_id, final_size, _retained) = self.encode_ops()?;

        let meta = self
            .desc
            .output
            .meta(self.desc.working)
            .with_hdr(self.desc.hdr);
        if let Some(target) = target {
            // Linear output also goes through the pass (code 3) here:
            // the working texture is pooled, the target is not.
            self.encode_output_to(&mut encoder, &working, working_read_id, target, final_size)?;
            let fence = self.fx.queue.submit([encoder.finish()?])?;
            self.release_scratch(fence);
            drop(working);
            let stats = self.finish_stats(started, pipelines_before);
            return Ok(Finished {
                texture: None,
                size: final_size,
                meta,
                fence,
                stats,
            });
        }

        if matches!(self.desc.output, Output::Linear) {
            let fence = self.fx.queue.submit([encoder.finish()?])?;
            self.release_scratch(fence);
            // The working texture becomes the pooled output, so it
            // correctly stays in `pool.live_bytes`.
            let stats = self.finish_stats(started, pipelines_before);
            return Ok(Finished {
                texture: Some(working),
                size: final_size,
                meta,
                fence,
                stats,
            });
        }

        let out = self.encode_output(&mut encoder, &working, working_read_id, final_size)?;
        let fence = self.fx.queue.submit([encoder.finish()?])?;
        self.release_scratch(fence);
        drop(working);
        let stats = self.finish_stats(started, pipelines_before);
        Ok(Finished {
            texture: Some(out),
            size: final_size,
            meta,
            fence,
            stats,
        })
    }

    /// [`Frame::finish`], then wait at most `timeout` for the GPU to
    /// complete it. The returned frame is ready for any consumer.
    ///
    /// # Errors
    ///
    /// As [`Frame::finish`], plus timeout or device loss while waiting.
    /// On timeout the submission is not cancelled, but the output frame
    /// is not returned; prefer [`Frame::finish`] + [`OutputFrame::wait_timeout`]
    /// when a retryable wait is needed.
    pub fn finish_and_wait(self, timeout: Duration) -> Result<OutputFrame> {
        let queue = self.fx.queue.clone();
        let out = self.finish()?;
        queue.wait_timeout(out.fence, timeout)?;
        Ok(out)
    }
}

/// Internal result of [`Frame::finish_impl`]: the pooled output
/// texture is present only for [`Frame::finish`]; a caller-owned
/// target stays with the caller.
struct Finished {
    texture: Option<SharedTexture>,
    size: [u32; 2],
    meta: ColorMeta,
    fence: SubmissionIndex,
    stats: FrameStats,
}

/// Reject output targets the output pass cannot write correctly.
/// Checked before encoding so a bad target costs no GPU work and
/// leaves temporal history untouched.
fn validate_output_target(target: &Texture, size: [u32; 2]) -> Result<()> {
    if [target.width(), target.height()] != size {
        return Err(Error::InvalidOutputTarget(
            "size does not match the finished frame size",
        ));
    }
    if target.mip_levels() != 1 {
        return Err(Error::InvalidOutputTarget(
            "target must have a single mip level",
        ));
    }
    match target.format() {
        TextureFormat::Rgba16Float
        | TextureFormat::Rgba32Float
        | TextureFormat::Rgba8Unorm
        | TextureFormat::Bgra8Unorm => {}
        TextureFormat::Rgba8UnormSrgb | TextureFormat::Bgra8UnormSrgb => {
            return Err(Error::InvalidOutputTarget(
                "sRGB target would double-encode; use the Unorm format",
            ));
        }
        _ => {
            return Err(Error::InvalidOutputTarget(
                "format must be Rgba16Float, Rgba32Float, Rgba8Unorm, or Bgra8Unorm",
            ));
        }
    }
    match target.kind() {
        TextureKind::Direct | TextureKind::DirectInterpolated => {}
        TextureKind::Interpolated => {
            return Err(Error::InvalidOutputTarget(
                "target must be Direct or DirectInterpolated (storage-writable)",
            ));
        }
    }
    if target.bindless_id(ResourceAccess::Write, 0).is_none() {
        return Err(Error::InvalidOutputTarget(
            "target has no storage-write bindless id",
        ));
    }
    Ok(())
}

/// 4:2:0 chroma is half resolution, so planar output needs an even
/// finished size.
const fn validate_planar_size(size: [u32; 2]) -> Result<()> {
    if !size[0].is_multiple_of(2) || !size[1].is_multiple_of(2) {
        return Err(Error::InvalidOutputTarget(
            "planar output needs an even finished size",
        ));
    }
    Ok(())
}

/// Reject planar plane sets the encode pass cannot write correctly.
/// Checked before encoding, like [`validate_output_target`].
fn validate_planar_planes(format: VideoFormat, planes: &[Texture], size: [u32; 2]) -> Result<()> {
    validate_planar_size(size)?;
    let layout = planar_plane_layout(format, size);
    if planes.len() != layout.len() {
        return Err(Error::InvalidOutputTarget(
            "plane count does not match the planar format",
        ));
    }
    for (plane, (plane_size, formats)) in planes.iter().zip(&layout) {
        if [plane.width(), plane.height()] != *plane_size {
            return Err(Error::InvalidOutputTarget(
                "plane size does not match the planar layout",
            ));
        }
        if plane.mip_levels() != 1 {
            return Err(Error::InvalidOutputTarget(
                "planes must have a single mip level",
            ));
        }
        if !formats.contains(&plane.format()) {
            return Err(Error::InvalidOutputTarget(
                "plane format does not match the planar layout",
            ));
        }
        match plane.kind() {
            TextureKind::Direct | TextureKind::DirectInterpolated => {}
            TextureKind::Interpolated => {
                return Err(Error::InvalidOutputTarget(
                    "planes must be Direct or DirectInterpolated (storage-writable)",
                ));
            }
        }
        if plane.bindless_id(ResourceAccess::Write, 0).is_none() {
            return Err(Error::InvalidOutputTarget(
                "plane has no storage-write bindless id",
            ));
        }
    }
    Ok(())
}

/// Frame finished into a caller-owned target texture.
///
/// Returned by [`Frame::finish_to`]. The texture stays with the
/// caller; this carries its color metadata and completion fence.
/// GPU work may still be in flight: see [`TargetFrame::fence`].
#[derive(Debug, Clone, Copy)]
pub struct TargetFrame {
    meta: ColorMeta,
    fence: SubmissionIndex,
    stats: FrameStats,
}

impl TargetFrame {
    /// Color metadata of the finished frame in the target texture.
    #[must_use]
    pub const fn meta(&self) -> ColorMeta {
        self.meta
    }

    /// Static HDR metadata attached via [`FrameDesc::with_hdr`],
    /// when set. Same value as `meta().hdr`.
    #[must_use]
    pub const fn hdr(&self) -> Option<HdrMetadata> {
        self.meta.hdr
    }

    /// Completion fence for the submission that wrote the target.
    /// Later submissions on the same queue are ordered after it; wait
    /// on it before use from another queue, device, or external
    /// consumer (present, encoder).
    #[must_use]
    pub const fn fence(&self) -> SubmissionIndex {
        self.fence
    }

    /// Encoding statistics for this frame (see [`FrameStats`]).
    #[must_use]
    pub const fn stats(&self) -> FrameStats {
        self.stats
    }

    /// Whether this frame's GPU work has completed. Never blocks.
    #[must_use]
    pub fn is_complete(&self, fx: &Ephekta) -> bool {
        fx.is_complete(self.fence)
    }

    /// Wait at most `timeout` for this frame to complete. Expiry does
    /// not cancel the submission; waiting again is allowed.
    ///
    /// # Errors
    ///
    /// Timeout or device loss while waiting.
    pub fn wait_timeout(&self, fx: &Ephekta, timeout: Duration) -> Result<()> {
        fx.wait_fence(self.fence, timeout)
    }

    /// Wait until this frame completes.
    ///
    /// # Errors
    ///
    /// Device loss while waiting.
    pub fn wait(&self, fx: &Ephekta) -> Result<()> {
        Ok(fx.queue.poll(Maintain::WaitForSubmission(self.fence))?)
    }
}

/// Frame finished into planar encoder planes.
///
/// Returned by [`Frame::finish_planar`]. The plane textures are
/// owned by this value (not pooled). GPU work may still be in
/// flight: see [`PlanarOutputFrame::fence`].
pub struct PlanarOutputFrame {
    planes: Vec<Texture>,
    format: VideoFormat,
    size: [u32; 2],
    meta: ColorMeta,
    fence: SubmissionIndex,
    stats: FrameStats,
}

impl PlanarOutputFrame {
    /// Plane textures in ngpu video layout order (NV12: Y, UV;
    /// YUV420P: Y, U, V; P010: Y, UV packed bytes).
    #[must_use]
    pub fn planes(&self) -> &[Texture] {
        &self.planes
    }

    #[must_use]
    pub const fn format(&self) -> VideoFormat {
        self.format
    }

    /// Finished frame size (the luma plane size).
    #[must_use]
    pub const fn size(&self) -> [u32; 2] {
        self.size
    }

    /// Color metadata of the signal in the planes.
    #[must_use]
    pub const fn meta(&self) -> ColorMeta {
        self.meta
    }

    /// Static HDR metadata attached via [`FrameDesc::with_hdr`],
    /// when set. Same value as `meta().hdr`.
    #[must_use]
    pub const fn hdr(&self) -> Option<HdrMetadata> {
        self.meta.hdr
    }

    /// Completion fence for the submission that wrote the planes.
    /// Later submissions on the same queue are ordered after it; wait
    /// on it before use from another queue, device, or external
    /// consumer (encoder).
    #[must_use]
    pub const fn fence(&self) -> SubmissionIndex {
        self.fence
    }

    /// Encoding statistics for this frame (see [`FrameStats`]).
    #[must_use]
    pub const fn stats(&self) -> FrameStats {
        self.stats
    }

    /// Whether this frame's GPU work has completed. Never blocks.
    #[must_use]
    pub fn is_complete(&self, fx: &Ephekta) -> bool {
        fx.is_complete(self.fence)
    }

    /// Wait at most `timeout` for this frame to complete. Expiry does
    /// not cancel the submission; waiting again is allowed.
    ///
    /// # Errors
    ///
    /// Timeout or device loss while waiting.
    pub fn wait_timeout(&self, fx: &Ephekta, timeout: Duration) -> Result<()> {
        fx.wait_fence(self.fence, timeout)
    }

    /// Wait until this frame completes.
    ///
    /// # Errors
    ///
    /// Device loss while waiting.
    pub fn wait(&self, fx: &Ephekta) -> Result<()> {
        Ok(fx.queue.poll(Maintain::WaitForSubmission(self.fence))?)
    }

    /// Read the planes back as tightly packed bytes, one `Vec` per
    /// plane in [`Self::planes`] order (verification / CPU encoder
    /// input). The readback is submitted on the same queue after
    /// this frame and waited on, so no prior
    /// [`PlanarOutputFrame::wait`] is needed.
    ///
    /// # Errors
    ///
    /// Missing bindless id, submit, or readback failure; on first
    /// readback, readback shader compilation failure (pipelines
    /// are lazy; see [`PipelineCache`]).
    pub fn read_planes(&self, fx: &Ephekta) -> Result<Vec<Vec<u8>>> {
        let mut out = Vec::with_capacity(self.planes.len());
        for plane in &self.planes {
            out.push(read_plane_bytes(fx, plane)?);
        }
        Ok(out)
    }
}

/// Read one plane texture back as tightly packed bytes through the
/// float readback pass, converting unorm channels back to bytes.
fn read_plane_bytes(fx: &Ephekta, plane: &Texture) -> Result<Vec<u8>> {
    let [w, h] = [plane.width(), plane.height()];
    let channels = match plane.format() {
        TextureFormat::R8Unorm => 1usize,
        TextureFormat::Rg8Unorm => 2,
        TextureFormat::Rgba8Unorm => 4,
        _ => {
            return Err(Error::InvalidOutputTarget(
                "plane format cannot be read back as bytes",
            ));
        }
    };
    let bytes = u64::from(w) * u64::from(h) * 16;
    let staging = fx.device.create_buffer(&BufferDesc {
        label: Some("ephekta-planar-readback"),
        size: bytes.max(16),
        kind: BufferKind::Scattered,
        element_stride: Some(16),
        flags: BufferFlags::COPY_SRC,
    })?;
    let source_id = plane
        .bindless_id(ResourceAccess::Read, 0)
        .ok_or(Error::MissingBindlessId("planar plane"))?;
    let output_id = staging
        .bindless_id(ResourceAccess::Write)
        .ok_or(Error::MissingBindlessId("staging"))?;
    let mut encoder = fx
        .device
        .create_command_encoder(Some("ephekta-planar-readback"));
    {
        let mut pass = encoder.begin_compute_pass(Some("ephekta-planar-readback"));
        pass.set_pipeline(&fx.pipelines.get(PipelineKind::Readback)?);
        pass.set_bindings(&[source_id, output_id], &[w, h]);
        pass.declare_uses(&[
            ResourceUse::texture(plane, Access::READ | Access::SAMPLED),
            ResourceUse::buffer(&staging, Access::WRITE),
        ]);
        pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
    }
    let index = fx.queue.submit([encoder.finish()?])?;
    fx.queue.wait_timeout(index, Duration::from_secs(30))?;
    let mut raw = vec![0u8; usize::try_from(bytes).unwrap_or(usize::MAX)];
    fx.queue.read_buffer(&staging, 0, &mut raw)?;
    let (pixels, _) = raw.as_chunks::<16>();
    let mut packed = Vec::with_capacity(pixels.len() * channels);
    for chunk in pixels {
        let (words, _) = chunk.as_chunks::<4>();
        for word in words.iter().take(channels) {
            let value = f32::from_le_bytes(*word);
            #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            packed.push((value.clamp(0.0, 1.0) * 255.0).round() as u8);
        }
    }
    Ok(packed)
}

/// Finished frame. The texture is pooled; dropping returns it.
/// Do not retain cloned references to it (contents change on reuse).
/// GPU work may still be in flight: see [`OutputFrame::fence`].
pub struct OutputFrame {
    texture: SharedTexture,
    size: [u32; 2],
    meta: ColorMeta,
    fence: SubmissionIndex,
    stats: FrameStats,
}

impl OutputFrame {
    #[must_use]
    pub fn texture(&self) -> &Texture {
        self.texture.texture()
    }

    /// Completion fence for the submission that produced this frame.
    /// Later submissions on the same queue are ordered after it; wait
    /// on it before use from another queue, device, or external
    /// consumer (present, encoder).
    #[must_use]
    pub const fn fence(&self) -> SubmissionIndex {
        self.fence
    }

    /// Encoding statistics for this frame (see [`FrameStats`]).
    #[must_use]
    pub const fn stats(&self) -> FrameStats {
        self.stats
    }

    /// Whether this frame's GPU work has completed. Never blocks.
    #[must_use]
    pub fn is_complete(&self, fx: &Ephekta) -> bool {
        fx.is_complete(self.fence)
    }

    /// Wait at most `timeout` for this frame to complete. Expiry does
    /// not cancel the submission; waiting again is allowed.
    ///
    /// # Errors
    ///
    /// Timeout or device loss while waiting.
    pub fn wait_timeout(&self, fx: &Ephekta, timeout: Duration) -> Result<()> {
        fx.wait_fence(self.fence, timeout)
    }

    /// Wait until this frame completes.
    ///
    /// # Errors
    ///
    /// Device loss while waiting.
    pub fn wait(&self, fx: &Ephekta) -> Result<()> {
        Ok(fx.queue.poll(Maintain::WaitForSubmission(self.fence))?)
    }

    #[must_use]
    pub const fn size(&self) -> [u32; 2] {
        self.size
    }

    #[must_use]
    pub const fn meta(&self) -> ColorMeta {
        self.meta
    }

    /// Static HDR metadata attached via [`FrameDesc::with_hdr`],
    /// when set. Same value as `meta().hdr`.
    #[must_use]
    pub const fn hdr(&self) -> Option<HdrMetadata> {
        self.meta.hdr
    }

    /// Read RGBA values as `f32` (verification / preview). The readback
    /// is submitted on the same queue after this frame and waited on,
    /// so no prior [`OutputFrame::wait`] is needed.
    ///
    /// # Errors
    ///
    /// Missing bindless id, submit, or readback failure; on first
    /// readback, readback shader compilation failure (pipelines
    /// are lazy; see [`PipelineCache`]).
    pub fn read_pixels(&self, fx: &Ephekta) -> Result<Vec<[f32; 4]>> {
        let [w, h] = self.size;
        let bytes = u64::from(w) * u64::from(h) * 16;
        let staging = fx.device.create_buffer(&BufferDesc {
            label: Some("ephekta-readback"),
            size: bytes.max(16),
            kind: BufferKind::Scattered,
            element_stride: Some(16),
            flags: BufferFlags::COPY_SRC,
        })?;
        let source_id = self
            .texture()
            .bindless_id(ResourceAccess::Read, 0)
            .ok_or(Error::MissingBindlessId("output"))?;
        let output_id = staging
            .bindless_id(ResourceAccess::Write)
            .ok_or(Error::MissingBindlessId("staging"))?;
        let mut encoder = fx.device.create_command_encoder(Some("ephekta-readback"));
        {
            let mut pass = encoder.begin_compute_pass(Some("ephekta-readback"));
            pass.set_pipeline(&fx.pipelines.get(PipelineKind::Readback)?);
            pass.set_bindings(&[source_id, output_id], &[w, h]);
            pass.declare_uses(&[
                ResourceUse::texture(self.texture(), Access::READ | Access::SAMPLED),
                ResourceUse::buffer(&staging, Access::WRITE),
            ]);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }
        let index = fx.queue.submit([encoder.finish()?])?;
        fx.queue.wait_timeout(index, Duration::from_secs(30))?;
        let mut raw = vec![0u8; usize::try_from(bytes).unwrap_or(usize::MAX)];
        fx.queue.read_buffer(&staging, 0, &mut raw)?;
        let (pixels, _) = raw.as_chunks::<16>();
        Ok(pixels
            .iter()
            .map(|c| {
                let (words, _) = c.as_chunks::<4>();
                let mut px = [0.0f32; 4];
                for (dst, src) in px.iter_mut().zip(words) {
                    *dst = f32::from_le_bytes(*src);
                }
                px
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_meta_presets() {
        assert_eq!(ColorMeta::bt709_limited().range, Range::Limited);
        assert_eq!(
            Output::Linear.meta(WorkingSpace::Linear709),
            ColorMeta::linear709()
        );
        assert_eq!(Transform::identity().scale, [1.0, 1.0]);
    }

    #[test]
    fn hdr_output_meta_is_full_range_rgb() {
        // The output pass writes full-range RGB texels; declaring a
        // limited-range YCbCr signal made receivers shift the colors.
        for (output, preset) in [
            (Output::HdrPq, ColorMeta::bt2020_pq_full()),
            (Output::HdrHlg, ColorMeta::bt2020_hlg_full()),
        ] {
            let meta = output.meta(WorkingSpace::Linear709);
            assert_eq!(meta, preset);
            assert_eq!(meta.range, Range::Full);
            assert_eq!(meta.matrix, Matrix::Identity);
            assert_eq!(meta.primaries, Primaries::Bt2020);
        }
        // The limited preset stays for YCbCr video input.
        assert_eq!(ColorMeta::bt2020_pq_limited().range, Range::Limited);
        assert_eq!(ColorMeta::bt2020_pq_limited().matrix, Matrix::Bt2020Ncl);
    }

    #[test]
    fn chroma_siting_presets_and_hdr_roundtrip() {
        assert_eq!(ColorMeta::bt601_limited().chroma_siting, ChromaSiting::Left);
        assert_eq!(ColorMeta::bt709_limited().chroma_siting, ChromaSiting::Left);
        assert_eq!(
            ColorMeta::bt2020_pq_limited().chroma_siting,
            ChromaSiting::TopLeft
        );
        assert_eq!(ColorMeta::srgb_full().hdr, None);
        let hdr = HdrMetadata::new()
            .with_mastering(MasteringDisplay::dci_p3_d65(1000.0, 0.0001))
            .with_max_cll(800.0)
            .with_max_fall(200.0);
        assert!(!hdr.is_empty());
        assert!(HdrMetadata::new().is_empty());
        let meta = ColorMeta::bt2020_pq_limited()
            .with_chroma_siting(ChromaSiting::Center)
            .with_hdr(Some(hdr));
        assert_eq!(meta.chroma_siting, ChromaSiting::Center);
        assert_eq!(meta.hdr, Some(hdr));
        assert_eq!(hdr.mastering.map(|m| m.white_point), Some([0.3127, 0.3290]));
        assert_eq!(FrameDesc::new([1, 1]).hdr, None);
        assert_eq!(FrameDesc::new([1, 1]).with_hdr(hdr).hdr, Some(hdr));
    }

    #[test]
    fn sdr_output_meta_matches_written_signal() {
        for (output, preset, range, transfer) in [
            (
                Output::SdrSrgb,
                ColorMeta::srgb_full(),
                Range::Full,
                Transfer::Srgb,
            ),
            (
                Output::SdrBt709,
                ColorMeta::bt709_rgb_full(),
                Range::Full,
                Transfer::Bt709,
            ),
            (
                Output::SdrSrgbLimited,
                ColorMeta::srgb_limited(),
                Range::Limited,
                Transfer::Srgb,
            ),
            (
                Output::SdrBt709Limited,
                ColorMeta::bt709_rgb_limited(),
                Range::Limited,
                Transfer::Bt709,
            ),
        ] {
            let meta = output.meta(WorkingSpace::Linear2020);
            assert_eq!(meta, preset, "{output:?}");
            assert_eq!(meta.range, range, "{output:?}");
            assert_eq!(meta.transfer, transfer, "{output:?}");
            // RGB texels, never a YCbCr matrix.
            assert_eq!(meta.matrix, Matrix::Identity, "{output:?}");
        }
        assert_eq!(
            Output::SdrBt709.meta(WorkingSpace::Linear709).primaries,
            Primaries::Bt709
        );
        // The YCbCr input preset is untouched.
        assert_eq!(ColorMeta::bt709_limited().matrix, Matrix::Bt709);
    }

    #[test]
    fn tone_map_auto_resolves_by_output() {
        assert_eq!(ToneMap::Auto.resolve(Output::SdrSrgb), ToneMap::Aces);
        for output in [
            Output::SdrBt709,
            Output::SdrSrgbLimited,
            Output::SdrBt709Limited,
        ] {
            assert_eq!(ToneMap::Auto.resolve(output), ToneMap::Aces);
        }
        assert_eq!(ToneMap::Auto.resolve(Output::HdrPq), ToneMap::None);
        assert_eq!(ToneMap::Auto.resolve(Output::HdrHlg), ToneMap::None);
        assert_eq!(ToneMap::Auto.resolve(Output::Linear), ToneMap::None);
        // Explicit operators are respected on every output.
        assert_eq!(ToneMap::Aces.resolve(Output::HdrPq), ToneMap::Aces);
        assert_eq!(ToneMap::None.resolve(Output::SdrSrgb), ToneMap::None);
        assert_eq!(FrameDesc::new([1, 1]).tone_map, ToneMap::Auto);
        assert_eq!(ToneMap::default(), ToneMap::Auto);
    }

    #[test]
    fn planar_desc_presets_and_validation() {
        assert_eq!(PlanarOutputDesc::nv12_bt709_limited().bits(), 8);
        assert_eq!(PlanarOutputDesc::yuv420p_bt709_limited().bits(), 8);
        assert_eq!(PlanarOutputDesc::p010_bt2020_pq_limited().bits(), 10);
        assert_eq!(
            PlanarOutputDesc::p010_bt2020_pq_limited().meta,
            ColorMeta::bt2020_pq_limited()
        );
        assert!(PlanarOutputDesc::nv12_bt709_limited().validate().is_ok());
        assert!(
            PlanarOutputDesc::new(VideoFormat::Nv12, ColorMeta::srgb_full())
                .validate()
                .is_err()
        );
        assert!(
            PlanarOutputDesc::new(
                VideoFormat::Nv12,
                ColorMeta::bt709_limited().with_transfer(Transfer::Linear),
            )
            .validate()
            .is_err()
        );
        // Layout: half-resolution chroma, packed P010 first.
        let layout = planar_plane_layout(VideoFormat::P010, [1920, 1080]);
        assert_eq!(layout[0].0, [1920, 1080]);
        assert_eq!(layout[1].0, [960, 540]);
        assert_eq!(layout[0].1[0], TextureFormat::Rg8Unorm);
        assert_eq!(planar_plane_layout(VideoFormat::Yuv420p, [4, 4]).len(), 3);
        assert_eq!(
            planar_plane_mode(VideoFormat::P010, 1, TextureFormat::Rg16Unorm),
            7
        );
        assert_eq!(
            planar_plane_mode(VideoFormat::Nv12, 1, TextureFormat::Rg8Unorm),
            1
        );
        assert!(validate_planar_size([4, 4]).is_ok());
        assert!(validate_planar_size([5, 4]).is_err());
    }

    #[test]
    fn layer_dispatch_rect_clamps_to_transformed_crop() {
        // Identity 8x8 layer in a 64x48 frame: rect is the layer
        // plus the one-pixel pad, clamped at the frame edge.
        assert_eq!(
            layer_dispatch_rect(Transform::identity(), [8.0, 8.0], [64, 48]),
            Some([0, 0, 9, 9])
        );
        // Offset layer: dispatch follows the placement, not the
        // whole frame.
        let moved = Transform::identity().with_translate([40.0, 30.0]);
        assert_eq!(
            layer_dispatch_rect(moved, [8.0, 8.0], [64, 48]),
            Some([39, 29, 10, 10])
        );
        // Negative scale flips about the anchor (translate point).
        let flipped = Transform::identity()
            .with_translate([32.0, 24.0])
            .with_scale([-1.0, 1.0]);
        assert_eq!(
            layer_dispatch_rect(flipped, [8.0, 8.0], [64, 48]),
            Some([23, 23, 10, 10])
        );
        // 90-degree rotation about the anchor swaps the extents.
        let rotated = Transform::identity()
            .with_translate([32.0, 24.0])
            .with_rotation(std::f32::consts::FRAC_PI_2);
        let rect = layer_dispatch_rect(rotated, [16.0, 4.0], [64, 48]).expect("rect");
        // Extents swap (4 wide, 16 tall) plus padding; f32
        // cos(pi/2) != 0 may widen the box by one more pixel.
        assert!((6..=7).contains(&rect[2]), "{rect:?}");
        assert!((18..=19).contains(&rect[3]), "{rect:?}");
        // Partially off-frame clamps; fully off-frame is None.
        let partial = Transform::identity().with_translate([-4.0, 44.0]);
        assert_eq!(
            layer_dispatch_rect(partial, [8.0, 8.0], [64, 48]),
            Some([0, 43, 5, 5])
        );
        let off = Transform::identity().with_translate([1000.0, 0.0]);
        assert_eq!(layer_dispatch_rect(off, [8.0, 8.0], [64, 48]), None);
        let off_neg = Transform::identity().with_translate([-100.0, -100.0]);
        assert_eq!(layer_dispatch_rect(off_neg, [8.0, 8.0], [64, 48]), None);
        // Extreme finite transforms clamp instead of overflowing.
        let huge = Transform::identity()
            .with_translate([1.0e30, 0.0])
            .with_scale([1.0e20, 1.0]);
        assert_eq!(layer_dispatch_rect(huge, [8.0, 8.0], [64, 48]), None);
        // A frame-filling layer covers the whole frame.
        assert_eq!(
            layer_dispatch_rect(Transform::identity(), [64.0, 48.0], [64, 48]),
            Some([0, 0, 64, 48])
        );
    }

    #[test]
    fn composite_params_use_buffer_not_user_words() {
        // 26 layer words exceed ngpu's 8 push-constant user slots;
        // as entry scalars they generated undefined `_uw8`..`_uw16`.
        let source = include_str!("shader/composite.slang");
        assert!(source.contains("BufRO<uint> params"));
        assert!(!source.contains("uint width, uint height"));
    }
}
