use crate::gpu::PooledTexture;
use ngpu::api::error::NgpuError;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

/// Default intermediate texture pool budget: sixteen 4K `Rgba16Float` frames.
///
/// The budget caps checked-out plus retained intermediate textures
/// (see [`crate::Ephekta::with_pool_budget`] for the exhaustion behavior).
pub const DEFAULT_POOL_BUDGET: u64 = 1 << 30;

/// A pooled intermediate texture under shared ownership. Temporal
/// history retains the very texture a frame returns as its working
/// image (ping-pong by ownership, no history copy pass); the frame
/// copy-on-writes before any later in-place operation would mutate
/// the retained history. See `Frame::ensure_unique_working`.
pub type SharedTexture<'d> = Arc<PooledTexture<'d>>;

/// What one finished frame cost to encode.
///
/// Returned by [`crate::OutputFrame::stats`], [`crate::TargetFrame::stats`], and
/// [`crate::PlanarOutputFrame::stats`]; every `finish*` variant reports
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
/// From [`crate::Ephekta::texture_pool_stats`] or [`FrameStats::pool`].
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
    /// [`crate::Ephekta::with_pool_budget`]).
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
    /// Invalid computer-vision parameters, or a detection whose
    /// candidate count exceeded the point-buffer capacity.
    InvalidCv(&'static str),
    /// Output target texture cannot receive the finished frame:
    /// wrong size, unsupported format, or no storage-write view.
    InvalidOutputTarget(&'static str),
    /// A resource or dispatch exceeds what ngpu can express:
    /// zero size, a format/kind pair with no typed form, or a
    /// workgroup count past the per-dimension limit.
    InvalidResource(&'static str),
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
            Self::InvalidCv(what) => write!(f, "invalid CV parameters: {what}"),
            Self::InvalidResource(what) => write!(f, "invalid resource: {what}"),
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
