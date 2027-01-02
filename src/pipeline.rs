use crate::gpu::ComputePipeline;
use crate::{Error, Result};
use ngpu::api::device::Device;
use ngpu::api::pipeline::ComputePipelineDesc;
use ngpu::api::shader::{ComputeStage, ShaderDesc};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::PoisonError;

/// One compute pipeline ephekta can create. Creation is lazy: a
/// kind is compiled the first time a frame (or readback) needs it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineKind {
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
    Planes,
    Mesh,
    Cv,
    CvNms,
    CvLk,
    CvWarp,
    CvFilter,
    CvDepth,
    CvTsdf,
    CvHist,
    CvCanny,
    CvSift,
    CvSiftMatch,
    CvRegion,
}

impl PipelineKind {
    /// Total number of pipelines in a fully warmed cache.
    pub(crate) const COUNT: usize = 32;

    fn create_cv<'d>(self, device: &Device<'d>) -> Result<ComputePipeline<'d>> {
        match self {
            Self::CvNms => pipeline(
                device,
                "ephekta-cv-nms",
                include_str!("shader/cv_nms.slang"),
            ),
            Self::CvLk => pipeline(device, "ephekta-cv-lk", include_str!("shader/cv_lk.slang")),
            Self::CvWarp => pipeline(
                device,
                "ephekta-cv-warp",
                include_str!("shader/cv_warp.slang"),
            ),
            Self::CvFilter => pipeline(
                device,
                "ephekta-cv-filter",
                include_str!("shader/cv_filter.slang"),
            ),
            Self::CvDepth => pipeline(
                device,
                "ephekta-cv-depth",
                include_str!("shader/cv_depth.slang"),
            ),
            Self::CvTsdf => pipeline(
                device,
                "ephekta-cv-tsdf",
                include_str!("shader/cv_tsdf.slang"),
            ),
            Self::CvHist => pipeline(
                device,
                "ephekta-cv-hist",
                include_str!("shader/cv_hist.slang"),
            ),
            Self::CvCanny => pipeline(
                device,
                "ephekta-cv-canny",
                include_str!("shader/cv_canny.slang"),
            ),
            Self::CvSift => pipeline(
                device,
                "ephekta-cv-sift",
                include_str!("shader/cv_sift.slang"),
            ),
            Self::CvSiftMatch => pipeline(
                device,
                "ephekta-cv-sift-match",
                include_str!("shader/cv_sift_match.slang"),
            ),
            Self::CvRegion => pipeline(
                device,
                "ephekta-cv-region",
                include_str!("shader/cv_region.slang"),
            ),
            // `Cv`, and only called from the CV arm of `create`.
            _ => pipeline(device, "ephekta-cv", include_str!("shader/cv.slang")),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one match arm per pipeline kind; splitting would scatter the registry"
    )]
    pub(crate) fn create<'d>(self, device: &Device<'d>) -> Result<ComputePipeline<'d>> {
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
            Self::LightShadeRt => lighting_pipeline_rt(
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
            Self::Planes => pipeline(
                device,
                "ephekta-planes",
                include_str!("shader/planes.slang"),
            ),
            Self::Mesh => pipeline(device, "ephekta-mesh", include_str!("shader/mesh.slang")),
            Self::Cv
            | Self::CvNms
            | Self::CvLk
            | Self::CvWarp
            | Self::CvFilter
            | Self::CvDepth
            | Self::CvTsdf
            | Self::CvHist
            | Self::CvCanny
            | Self::CvSift
            | Self::CvSiftMatch
            | Self::CvRegion => self.create_cv(device),
        }
    }
}

/// Lazily created compute pipelines, shareable between [`crate::Ephekta`]
/// instances on the same device.
///
/// Obtain one from [`crate::Ephekta::pipeline_cache`] and pass it to
/// [`crate::Ephekta::with_pipeline_cache`] for another instance (preview +
/// export, say): pipelines the first instance already compiled are
/// reused instead of recompiled, and pipelines neither instance
/// uses are never compiled at all. Cloning a cache is cheap; all
/// clones share the same pipelines.
///
/// A cache carries the device brand `'d`: it can only be passed
/// to an instance on the same device, by construction.
#[derive(Clone)]
pub struct PipelineCache<'d> {
    pub(crate) inner: Arc<Mutex<PipelineCacheInner<'d>>>,
}

pub struct PipelineCacheInner<'d> {
    pub(crate) device: Device<'d>,
    pub(crate) clear: Option<ComputePipeline<'d>>,
    pub(crate) composite: Option<ComputePipeline<'d>>,
    pub(crate) output: Option<ComputePipeline<'d>>,
    pub(crate) readback: Option<ComputePipeline<'d>>,
    pub(crate) geom_cull: Option<ComputePipeline<'d>>,
    pub(crate) geom_bin_count: Option<ComputePipeline<'d>>,
    pub(crate) geom_scan: Option<ComputePipeline<'d>>,
    pub(crate) geom_bin_fill: Option<ComputePipeline<'d>>,
    pub(crate) geom_raster: Option<ComputePipeline<'d>>,
    pub(crate) geom_resolve: Option<ComputePipeline<'d>>,
    pub(crate) post: Option<ComputePipeline<'d>>,
    pub(crate) light_visibility: Option<ComputePipeline<'d>>,
    pub(crate) light_shade: Option<ComputePipeline<'d>>,
    pub(crate) light_temporal: Option<ComputePipeline<'d>>,
    pub(crate) light_atrous: Option<ComputePipeline<'d>>,
    pub(crate) light_shade_rt: Option<ComputePipeline<'d>>,
    pub(crate) temporal: Option<ComputePipeline<'d>>,
    pub(crate) planar: Option<ComputePipeline<'d>>,
    pub(crate) planes: Option<ComputePipeline<'d>>,
    pub(crate) mesh: Option<ComputePipeline<'d>>,
    pub(crate) cv: Option<ComputePipeline<'d>>,
    pub(crate) cv_nms: Option<ComputePipeline<'d>>,
    pub(crate) cv_lk: Option<ComputePipeline<'d>>,
    pub(crate) cv_warp: Option<ComputePipeline<'d>>,
    pub(crate) cv_filter: Option<ComputePipeline<'d>>,
    pub(crate) cv_depth: Option<ComputePipeline<'d>>,
    pub(crate) cv_tsdf: Option<ComputePipeline<'d>>,
    pub(crate) cv_hist: Option<ComputePipeline<'d>>,
    pub(crate) cv_canny: Option<ComputePipeline<'d>>,
    pub(crate) cv_sift: Option<ComputePipeline<'d>>,
    pub(crate) cv_sift_match: Option<ComputePipeline<'d>>,
    pub(crate) cv_region: Option<ComputePipeline<'d>>,
    pub(crate) created: usize,
}

impl<'d> PipelineCache<'d> {
    pub(crate) fn new(device: &Device<'d>) -> Self {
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
                planes: None,
                mesh: None,
                cv: None,
                cv_nms: None,
                cv_lk: None,
                cv_warp: None,
                cv_filter: None,
                cv_depth: None,
                cv_tsdf: None,
                cv_hist: None,
                cv_canny: None,
                cv_sift: None,
                cv_sift_match: None,
                cv_region: None,
                created: 0,
            })),
        }
    }

    /// Pipelines compiled so far, out of
    /// [`Self::pipeline_count`]. Zero right after
    /// [`crate::Ephekta::new`]; grows on first use of each phase.
    #[must_use]
    pub fn created_count(&self) -> usize {
        self.lock().created
    }

    /// Total pipelines a fully warmed cache holds.
    #[must_use]
    pub const fn pipeline_count(&self) -> usize {
        PipelineKind::COUNT
    }

    pub(crate) fn lock(&self) -> std::sync::MutexGuard<'_, PipelineCacheInner<'d>> {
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
    pub(crate) fn get(&self, kind: PipelineKind) -> Result<ComputePipeline<'d>> {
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
            planes,
            mesh,
            cv,
            cv_nms,
            cv_lk,
            cv_warp,
            cv_filter,
            cv_depth,
            cv_tsdf,
            cv_hist,
            cv_canny,
            cv_sift,
            cv_sift_match,
            cv_region,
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
            PipelineKind::Planes => planes,
            PipelineKind::Mesh => mesh,
            PipelineKind::Cv => cv,
            PipelineKind::CvNms => cv_nms,
            PipelineKind::CvLk => cv_lk,
            PipelineKind::CvWarp => cv_warp,
            PipelineKind::CvFilter => cv_filter,
            PipelineKind::CvDepth => cv_depth,
            PipelineKind::CvTsdf => cv_tsdf,
            PipelineKind::CvHist => cv_hist,
            PipelineKind::CvCanny => cv_canny,
            PipelineKind::CvSift => cv_sift,
            PipelineKind::CvSiftMatch => cv_sift_match,
            PipelineKind::CvRegion => cv_region,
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

pub fn geom_pipeline<'d>(
    device: &Device<'d>,
    label: &str,
    entry: &str,
) -> Result<ComputePipeline<'d>> {
    let source = format!("{}{}", include_str!("shader/geom_common.slang"), entry);
    pipeline(device, label, &source)
}

pub fn lighting_pipeline<'d>(
    device: &Device<'d>,
    label: &str,
    entry: &str,
) -> Result<ComputePipeline<'d>> {
    let source = format!("{}{}", include_str!("shader/lighting_common.slang"), entry);
    pipeline(device, label, &source)
}

pub fn lighting_pipeline_rt<'d>(
    device: &Device<'d>,
    label: &str,
    entry: &str,
) -> Result<ComputePipeline<'d>> {
    let source = format!("{}{}", include_str!("shader/lighting_common.slang"), entry);
    let proof = device
        .capability_ray_query()
        .ok_or(Error::RayQueryUnsupported)?;
    pipeline_with_proof(device, label, &source, proof)
}

pub fn pipeline<'d>(device: &Device<'d>, label: &str, source: &str) -> Result<ComputePipeline<'d>> {
    pipeline_with_proof(device, label, source, ())
}

fn pipeline_with_proof<'d, P: ngpu::api::accel::RayQueryProof<'d>>(
    device: &Device<'d>,
    label: &str,
    source: &str,
    proof: P,
) -> Result<ComputePipeline<'d>> {
    let shader = device.create_shader_as::<ComputeStage>(&ShaderDesc {
        label: Some(label),
        source,
        gpu_types: &[],
    })?;
    Ok(device.create_compute_pipeline(
        proof,
        None,
        &ComputePipelineDesc {
            label: Some(label),
            shader: &shader,
        },
    )?)
}
