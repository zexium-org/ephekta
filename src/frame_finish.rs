use crate::gpu::Texture;
use crate::{
    CropRect, Error, Finished, Frame, LayerRecord, OutputFrame, PipelineKind, PlanarOutputDesc,
    PlanarOutputFrame, Range, Result, SharedTexture, TargetFrame, WorkingSpace, chroma_siting_code,
    layer_dispatch_rect, matrix_code, planar_plane_layout, primaries_code, transfer_code,
    validate_output_target, validate_planar_planes, validate_planar_size,
};
use ngpu::api::encoder::{BufferUse, ResourceUse, TextureUse};
use ngpu::api::resource::{ResourceAccess, TextureFlags, TextureFormat, TextureKind};
use std::time::Duration;
use std::time::Instant;

impl<'d> Frame<'d, '_> {
    /// Finish the frame: clear, execute recorded operations in
    /// recording order, convert to the
    /// output space, submit, and return the output texture with its
    /// metadata and completion fence. This does **not** wait for the GPU:
    /// several frames may be in flight at once (preview + export, or
    /// frame pipelining). Work submitted later on the same queue is
    /// ordered after this frame, so [`crate::OutputFrame::read_pixels`] and the
    /// next [`crate::Ephekta::begin`] are safe without waiting; before handing
    /// the texture to another queue, device, or external consumer, wait
    /// on [`crate::OutputFrame::fence`] ([`crate::OutputFrame::wait_timeout`]) or poll
    /// [`crate::OutputFrame::is_complete`]. Use [`crate::Frame::finish_and_wait`] for
    /// the synchronous behavior, or [`crate::Frame::finish_to`] to write into a
    /// caller-owned texture instead of the pooled output.
    ///
    /// # Errors
    ///
    /// Pool exhaustion, missing bindless id, submit failure, or —
    /// on first use of a phase — shader compilation / pipeline
    /// creation failure for that phase's pipeline (pipelines are
    /// lazy; see [`crate::PipelineCache`]).
    pub fn finish(self) -> Result<OutputFrame<'d>> {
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
    /// completion fence. Like [`crate::Frame::finish`] this does **not** wait
    /// for the GPU: work submitted later on the same queue is ordered
    /// after this frame, but before handing `target` to another queue,
    /// device, or external consumer (present, encoder), wait on
    /// [`crate::TargetFrame::fence`] ([`crate::TargetFrame::wait_timeout`]) or poll
    /// [`crate::TargetFrame::is_complete`]. Use [`crate::Frame::finish_to_and_wait`]
    /// for the synchronous behavior.
    ///
    /// `target` must match the finished size (the upscale target when
    /// recorded, otherwise the frame size), have a single mip level,
    /// be `Direct` or `DirectInterpolated` (storage-writable), and use
    /// `Rgba16Float`, `Rgba32Float`, `Rgba8Unorm`, or `Bgra8Unorm`.
    /// sRGB formats are rejected: the output pass already encodes, so
    /// an sRGB view would encode twice. 8-bit targets clamp values to
    /// `0.0..=1.0`. For planar encoder formats (NV12/YUV420P/P010) use
    /// [`crate::Frame::finish_to_planar`] or [`crate::Frame::finish_planar`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOutputTarget`] for an unsuitable target
    /// (checked before any GPU work is encoded), otherwise as
    /// [`crate::Frame::finish`].
    pub fn finish_to(self, target: &Texture<'d>) -> Result<TargetFrame<'d>> {
        validate_output_target(target, self.final_size())?;
        let finished = self.finish_impl(Some(target))?;
        Ok(TargetFrame {
            meta: finished.meta,
            fence: finished.fence,
            stats: finished.stats,
        })
    }

    /// [`crate::Frame::finish_to`], then wait at most `timeout` for the GPU
    /// to complete it. The target is ready for any consumer on return.
    ///
    /// # Errors
    ///
    /// As [`crate::Frame::finish_to`], plus timeout or device loss while
    /// waiting. On timeout the submission is not cancelled, but the
    /// result is not returned; prefer [`crate::Frame::finish_to`] +
    /// [`crate::TargetFrame::wait_timeout`] when a retryable wait is needed.
    pub fn finish_to_and_wait(
        self,
        target: &Texture<'d>,
        timeout: Duration,
    ) -> Result<TargetFrame<'d>> {
        let queue = self.fx.queue.clone();
        let out = self.finish_to(target)?;
        queue.wait_timeout(out.fence, timeout)?;
        Ok(out)
    }

    /// Finish the frame into newly allocated planar encoder planes
    /// (NV12/YUV420P/P010 per `desc`), submit, and return the planes
    /// with metadata and completion fence. Like [`crate::Frame::finish`]
    /// this does **not** wait for the GPU; wait on
    /// [`crate::PlanarOutputFrame::fence`] before handing the planes to
    /// another queue, device, or external consumer (encoder). Use
    /// [`crate::Frame::finish_to_planar`] to write into caller-owned plane
    /// textures instead.
    ///
    /// The finished size must be even in both axes. Plane textures
    /// follow ngpu's video layout (NV12: `R8Unorm` + `Rg8Unorm`,
    /// YUV420P: `R8Unorm` x3, P010: `Rg8Unorm` + `Rgba8Unorm`
    /// holding raw 16-bit codes), are storage-writable and sampled,
    /// and can be read back with [`crate::PlanarOutputFrame::read_planes`]
    /// or composited again as a layer through an uploaded
    /// [`crate::PlanarVideoFrame`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOutputTarget`] for an odd finished size or an
    /// unsuitable `desc` (checked before any GPU work is encoded),
    /// otherwise as [`crate::Frame::finish`].
    pub fn finish_planar(self, desc: PlanarOutputDesc) -> Result<PlanarOutputFrame<'d>> {
        desc.validate()?;
        validate_planar_size(self.final_size())?;
        let planes = planar_plane_layout(desc.format, self.final_size())
            .into_iter()
            .map(|(size, formats)| {
                // Packed-byte layout (first listed) for P010.
                let format = formats.first().copied().unwrap_or(TextureFormat::R8Unorm);
                crate::gpu::create_texture(
                    &self.fx.device,
                    Some("ephekta-planar-plane"),
                    [size[0], size[1]],
                    format,
                    TextureKind::DirectInterpolated,
                    TextureFlags::COPY_SRC,
                    1,
                )
            })
            .collect::<Result<Vec<Texture<'d>>>>()?;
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

    /// [`crate::Frame::finish_planar`], then wait at most `timeout` for the
    /// GPU to complete it. The planes are ready for any consumer on
    /// return.
    ///
    /// # Errors
    ///
    /// As [`crate::Frame::finish_planar`], plus timeout or device loss
    /// while waiting. On timeout the submission is not cancelled,
    /// but the result is not returned.
    pub fn finish_planar_and_wait(
        self,
        desc: PlanarOutputDesc,
        timeout: Duration,
    ) -> Result<PlanarOutputFrame<'d>> {
        let queue = self.fx.queue.clone();
        let out = self.finish_planar(desc)?;
        queue.wait_timeout(out.fence, timeout)?;
        Ok(out)
    }

    /// Finish the frame into caller-owned planar `planes` (for
    /// example encoder input textures), submit, and return the
    /// output color metadata with the completion fence. Like
    /// [`crate::Frame::finish_to`] this does **not** wait for the GPU.
    ///
    /// `planes` must match `desc.format`'s layout at the finished
    /// size (which must be even in both axes): NV12 is `R8Unorm`
    /// (full) + `Rg8Unorm` (half), YUV420P is `R8Unorm` x3, P010 is
    /// either packed bytes (`Rg8Unorm` + `Rgba8Unorm`, raw 16-bit
    /// codes) or true 16-bit views (`R16Unorm` + `Rg16Unorm`, as an
    /// imported P010 image exposes). Every plane must have a single
    /// mip level and be `Direct` or `DirectInterpolated`
    /// (storage-writable); sampled-only planes such as
    /// [`crate::PlanarVideoFrame`]'s cannot receive output.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOutputTarget`] for an unsuitable `desc`,
    /// size, or plane set (checked before any GPU work is encoded),
    /// otherwise as [`crate::Frame::finish`].
    pub fn finish_to_planar(
        self,
        desc: PlanarOutputDesc,
        planes: &[Texture<'d>],
    ) -> Result<TargetFrame<'d>> {
        desc.validate()?;
        validate_planar_planes(desc.format, planes, self.final_size())?;
        let finished = self.finish_planar_impl(desc, planes)?;
        Ok(TargetFrame {
            meta: finished.meta,
            fence: finished.fence,
            stats: finished.stats,
        })
    }

    /// [`crate::Frame::finish_to_planar`], then wait at most `timeout` for
    /// the GPU to complete it.
    ///
    /// # Errors
    ///
    /// As [`crate::Frame::finish_to_planar`], plus timeout or device loss
    /// while waiting. On timeout the submission is not cancelled,
    /// but the result is not returned.
    pub fn finish_to_planar_and_wait(
        self,
        desc: PlanarOutputDesc,
        planes: &[Texture<'d>],
        timeout: Duration,
    ) -> Result<TargetFrame<'d>> {
        let queue = self.fx.queue.clone();
        let out = self.finish_to_planar(desc, planes)?;
        queue.wait_timeout(out.fence, timeout)?;
        Ok(out)
    }

    pub(crate) fn finish_planar_impl(
        mut self,
        desc: PlanarOutputDesc,
        planes: &[Texture<'d>],
    ) -> Result<Finished<'d>> {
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
    pub(crate) fn encode_layer(
        &self,
        encoder: &mut crate::gpu::CommandEncoder<'d>,
        working: &SharedTexture<'d>,
        layer: &LayerRecord<'d>,
        retained: &mut Vec<crate::gpu::Buffer<'d>>,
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
        self.fx.queue.write_buffer_sync(&params, 0, &raw)?;
        let mut ids = [working_id; 5];
        for (slot, plane) in ids.iter_mut().skip(1).take(3).zip(&layer.planes) {
            *slot = plane
                .bindless_id(ResourceAccess::Read, 0)
                .ok_or(Error::MissingBindlessId("layer plane"))?;
        }
        ids[4] = Self::buffer_id(&params, ResourceAccess::Read, "composite params")?;
        self.note_pass();
        let pass = crate::gpu::begin_compute(&mut *encoder, Some("ephekta-composite"));
        let mut pass = pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::Composite)?);
        pass.set_bindings(&ids[..], ngpu::api::encoder::PushWords::EMPTY);
        let mut uses = vec![
            ResourceUse::texture(working.texture(), TextureUse::COMPUTE_STORAGE_WRITE),
            ResourceUse::buffer(&params, BufferUse::COMPUTE_STORAGE_READ),
        ];
        uses.extend(
            layer
                .planes
                .iter()
                .map(|plane| ResourceUse::texture(plane, TextureUse::COMPUTE_SAMPLED_READ)),
        );
        pass.declare_uses(&uses);
        self.note_dispatch(rect[2].div_ceil(16), rect[3].div_ceil(16), 1);
        pass.dispatch_workgroups(
            crate::gpu::workgroups(rect[2].div_ceil(16))?,
            crate::gpu::workgroups(rect[3].div_ceil(16))?,
            crate::gpu::workgroups(1)?,
        );
        drop(pass);
        retained.push(params);
        Ok(())
    }
}
