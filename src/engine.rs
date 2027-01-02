use crate::gpu::Buffer;
use crate::graph::{Graph, Pass};
use crate::{
    DEFAULT_POOL_BUDGET, Error, Frame, FrameDesc, FrameStats, PipelineCache, PoolStats, Result,
    SharedTexture, SubmissionIndex,
};
use ngpu::api::device::{Device, Maintain, Queue, RetainedBudget};
use ngpu::api::pool::TexturePool;
use std::cell::RefCell;
use std::time::Duration;

/// ephekta context. ngpu handles are lightweight shared references;
/// clones are retained.
pub struct Ephekta<'d> {
    pub(crate) device: Device<'d>,
    pub(crate) queue: Queue<'d>,
    pub(crate) pool: TexturePool<'d>,
    pub(crate) pool_budget: u64,
    pub(crate) pipelines: PipelineCache<'d>,
    /// SVGF history: (shaded, visibility, size) of the previous frame.
    pub(crate) history: RefCell<Option<(SharedTexture<'d>, SharedTexture<'d>, [u32; 2])>>,
    /// TAA history: (resolved, size) of the previous frame.
    pub(crate) taa_history: RefCell<Option<(SharedTexture<'d>, [u32; 2])>>,
    /// Reusable per-frame scratch buffers (params, geometry, lighting).
    /// An entry is handed out again only after the submission that last
    /// used it has completed, so a host `write_buffer` into it can never
    /// race GPU reads from an in-flight frame.
    pub(crate) scratch_pool: RefCell<Vec<ScratchBuffer<'d>>>,
    /// Histogram pyramid of [`Ephekta::extrude`], rewritten by every call.
    pub(crate) mesh_heap: RefCell<Option<Buffer<'d>>>,
}

/// One pooled scratch buffer and the last submission that read it.
pub struct ScratchBuffer<'d> {
    pub(crate) buffer: Buffer<'d>,
    pub(crate) stride: u32,
    pub(crate) last_use: Option<SubmissionIndex<'d>>,
}

/// Cap on retained scratch buffers; geometry tile lists alone can
/// reach tens of MiB, so the largest entries are evicted past this.
pub const SCRATCH_POOL_BUDGET: u64 = 128 << 20;

impl<'d> Ephekta<'d> {
    /// Create a context. No shaders are compiled here: pipelines
    /// are created lazily on first use (see [`crate::PipelineCache`]), so
    /// construction cannot fail on a shader this caller never uses.
    /// The `Result` is kept for signature stability.
    ///
    /// # Errors
    ///
    /// Currently none; kept fallible so future construction-time
    /// setup does not break callers.
    pub fn new(device: &Device<'d>, queue: &Queue<'d>) -> Result<Self> {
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
    ///   requested, budget … bytes"). The frame is not submitted. Holding many [`crate::OutputFrame`]s (or a large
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
    pub fn with_pool_budget(
        device: &Device<'d>,
        queue: &Queue<'d>,
        budget_bytes: u64,
    ) -> Result<Self> {
        Ok(Self::with_pipeline_cache(
            device,
            queue,
            budget_bytes,
            PipelineCache::new(device),
        ))
    }

    /// Create a context sharing `pipelines` with another instance
    /// on the same `device` (see [`crate::PipelineCache`]): already
    /// compiled pipelines are reused, the rest still compile
    /// lazily on first use by either instance. The texture pool,
    /// temporal history, and scratch pool stay per-instance, so a
    /// preview and an export instance do not share history.
    #[must_use]
    pub fn with_pipeline_cache(
        device: &Device<'d>,
        queue: &Queue<'d>,
        budget_bytes: u64,
        pipelines: PipelineCache<'d>,
    ) -> Self {
        Self {
            device: device.clone(),
            queue: queue.clone(),
            pool: TexturePool::new(
                device,
                queue,
                RetainedBudget {
                    max_bytes: Some(budget_bytes),
                    max_count: None,
                },
            ),
            pool_budget: budget_bytes,
            pipelines,
            history: RefCell::new(None),
            taa_history: RefCell::new(None),
            scratch_pool: RefCell::new(Vec::new()),
            mesh_heap: RefCell::new(None),
        }
    }

    /// This instance's pipeline cache, for sharing with another
    /// instance on the same device via
    /// [`Self::with_pipeline_cache`]. Cheap to clone.
    #[must_use]
    pub fn pipeline_cache(&self) -> PipelineCache<'d> {
        self.pipelines.clone()
    }

    /// Begin recording a frame.
    ///
    /// Several frames may be recorded at the same time from one
    /// context (for example a preview frame and an export frame
    /// recorded alternately); recording only stores operations, and
    /// each [`crate::Frame::finish`] encodes and submits independently.
    ///
    /// Temporal history (TAA and SVGF) is shared by the context and
    /// is consumed and replaced at `finish` time, not at `begin`
    /// time. Finish order therefore defines the history chain: the
    /// first frame to finish accumulates against the retained
    /// history and installs its own result, and the next frame to
    /// finish accumulates against that. Interleaving two temporal
    /// streams on one context mixes their history; use separate
    /// contexts (or [`crate::Ephekta::reset_history`] between finishes)
    /// when streams must stay independent.
    ///
    /// # Errors
    ///
    /// Frame size contains zero.
    pub fn begin(&self, desc: FrameDesc) -> Result<Frame<'d, '_>> {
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
    /// Call this on a scene cut or seek, before [`crate::Ephekta::begin`]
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
    pub fn is_complete(&self, fence: SubmissionIndex<'d>) -> bool {
        self.queue.is_complete(fence)
    }

    /// Wait at most `timeout` for `fence`. Expiry does not cancel the
    /// submission; waiting again is allowed.
    ///
    /// # Errors
    ///
    /// Timeout, a fence from another queue, or device loss while waiting.
    pub fn wait_fence(&self, fence: SubmissionIndex<'d>, timeout: Duration) -> Result<()> {
        Ok(self.queue.wait_timeout(fence, timeout)?)
    }

    /// Reclaim completed submissions without blocking. Call once per
    /// frame when pipelining several [`crate::Frame::finish`] submissions.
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
