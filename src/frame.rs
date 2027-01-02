use crate::gpu::Texture;
use crate::graph::{Graph, Pass};
use crate::{
    Blend, ChromaSiting, ColorMeta, Effect, Ephekta, Error, FrameDesc, FrameStats, ImportedFrame,
    ImportedTexture, Instance, LayerRecord, LayerSource, Matrix, Primaries, Result, ScratchBuffer,
    Shape, TaaOptions, Transfer, Transform, UpscaleOptions, VideoFormat, geometry, lighting,
    planes::PlaneScene,
};
use ngpu::api::resource::TextureFormat;
use std::cell::RefCell;
use std::time::Instant;

/// One recorded operation. [`crate::Frame::finish`] executes operations in
/// exactly the order they were recorded, so effects can sit between
/// layers (per-layer effects) and geometry/lighting can interleave
/// with compositing.
pub enum FrameOp<'d> {
    Layer(LayerRecord<'d>),
    Instances(geometry::InstanceBatch<'d>),
    Effect(Effect<'d>),
    Lighting(lighting::LightingScene),
    Planes(Box<PlaneScene<'d>>),
    Taa(TaaOptions),
    Upscale(UpscaleOptions),
}

impl FrameOp<'_> {
    /// The internal pass this operation records as; used to verify
    /// the recorded pass order against the operations at finish.
    pub(crate) const fn pass(&self) -> Pass {
        match self {
            Self::Layer(_) => Pass::Composite,
            Self::Instances(_) => Pass::Geometry,
            Self::Effect(_) => Pass::Post,
            Self::Lighting(_) | Self::Planes(_) => Pass::Lighting,
            Self::Taa(_) => Pass::Temporal,
            Self::Upscale(_) => Pass::Upscale,
        }
    }
}

/// Frame being recorded. Operations are stored and encoded at
/// [`crate::Frame::finish`] in recording order.
pub struct Frame<'d, 'a> {
    pub(crate) fx: &'a Ephekta<'d>,
    pub(crate) desc: FrameDesc,
    /// Working size at the current recording point: `desc.size`
    /// until an upscale is recorded, its target afterwards.
    /// Coordinates (layer transforms, instance positions) are in
    /// pixels of the working size at their recording point.
    pub(crate) current_size: [u32; 2],
    pub(crate) graph: Graph,
    pub(crate) ops: Vec<FrameOp<'d>>,
    pub(crate) layers_recorded: usize,
    pub(crate) taa_recorded: bool,
    pub(crate) upscale_recorded: bool,
    /// Scratch buffers allocated for this frame; returned to the
    /// [`crate::Ephekta`] pool, tagged with the submission fence, at submit.
    pub(crate) scratch: RefCell<Vec<ScratchBuffer<'d>>>,
    /// Encoding counters accumulated for [`FrameStats`].
    pub(crate) stats: RefCell<FrameStats>,
}

pub const fn matrix_code(matrix: Matrix) -> u32 {
    match matrix {
        Matrix::Bt601 => 0,
        Matrix::Bt709 => 1,
        Matrix::Bt2020Ncl => 2,
        Matrix::Identity => 3,
    }
}

pub const fn transfer_code(transfer: Transfer) -> u32 {
    match transfer {
        Transfer::Linear => 0,
        Transfer::Bt709 => 1,
        Transfer::Srgb => 2,
        Transfer::Pq => 3,
        Transfer::Hlg => 4,
    }
}

pub const fn primaries_code(primaries: Primaries) -> u32 {
    match primaries {
        Primaries::Bt601 => 0,
        Primaries::Bt709 => 1,
        Primaries::Bt2020 => 2,
        Primaries::Srgb => 3,
    }
}

/// H.273 `chroma_sample_loc_type` numbering.
pub const fn chroma_siting_code(siting: ChromaSiting) -> u32 {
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
pub fn layer_dispatch_rect(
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

impl<'d> Frame<'d, '_> {
    #[expect(clippy::cast_precision_loss)]
    /// Composite one layer over the layers below it.
    ///
    /// # Errors
    ///
    /// Transform or opacity is non-finite, scale is zero, or the crop
    /// rectangle is empty or outside the source.
    pub fn layer(
        &mut self,
        source: LayerSource<'d, '_>,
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
            LayerSource::Video2(frame) => {
                Self::video_record(frame, meta, transform, blend, opacity)
            }
            LayerSource::Video3(frame) => {
                Self::video_record(frame, meta, transform, blend, opacity)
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

    fn video_record<const PLANES: usize>(
        frame: &crate::PlanarVideoFrame<'d, PLANES>,
        meta: ColorMeta,
        transform: Transform,
        blend: Blend,
        opacity: f32,
    ) -> LayerRecord<'d> {
        let planes = frame.planes();
        let first = &planes[0];
        let pick = |i: usize| planes.get(i).unwrap_or(first).clone().erase_kind();
        LayerRecord {
            planes: [pick(0), pick(1), pick(2)],
            mode: match frame.format() {
                VideoFormat::Nv12 => 1,
                VideoFormat::Yuv420p => 2,
                // Imported planes are 16-bit views; uploads are packed bytes.
                VideoFormat::P010 if first.format() == TextureFormat::R16Unorm => 4,
                VideoFormat::P010 => 3,
            },
            src_size: [frame.width(), frame.height()],
            meta,
            transform,
            blend,
            opacity,
        }
    }

    /// Composite an imported frame with its stored color metadata.
    ///
    /// # Errors
    ///
    /// As [`Self::layer`].
    pub fn imported_layer(
        &mut self,
        imported: &ImportedFrame<'d>,
        transform: Transform,
        blend: Blend,
        opacity: f32,
    ) -> Result<()> {
        self.layer(
            imported.source(),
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
        imported: &ImportedTexture<'d>,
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
    pub fn instances(&mut self, instances: &[Instance], atlas: Option<&Texture<'d>>) -> Result<()> {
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
    pub fn effect(&mut self, effect: Effect<'d>) -> Result<()> {
        effect.validate()?;
        self.ops.push(FrameOp::Effect(effect));
        self.graph.push(Pass::Post);
        Ok(())
    }

    /// Record TAA resolve against the previous frame's resolved
    /// image (kept in [`crate::Ephekta`]). Applied at this point in the
    /// recording order. Pair with [`crate::temporal::jitter`].
    /// History is dropped when the working size changes, or on demand
    /// with [`crate::Ephekta::reset_history`] (scene cut / seek).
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

    pub(crate) fn note_pass(&self) {
        self.stats.borrow_mut().passes += 1;
    }

    pub(crate) fn note_dispatch(&self, x: u32, y: u32, z: u32) {
        let mut stats = self.stats.borrow_mut();
        stats.dispatches += 1;
        stats.workgroups += u64::from(x) * u64::from(y) * u64::from(z);
    }

    /// Snapshot the accumulated counters as the finished frame's
    /// [`FrameStats`], filling in the pool occupancy, pipelines
    /// compiled during `finish`, and CPU encode+submit time.
    pub(crate) fn finish_stats(&self, started: Instant, pipelines_before: usize) -> FrameStats {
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
}
