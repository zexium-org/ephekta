use crate::gpu::{Buffer, Texture};
use crate::{
    Error, Finished, Frame, FrameOp, Output, OutputFrame, PipelineKind, Result, SharedTexture,
    TaaOptions, planes::PlaneScene,
};
use ngpu::api::encoder::{ResourceUse, TextureUse};
use ngpu::api::resource::ResourceAccess;
use std::sync::Arc;
use std::time::Duration;
use std::time::Instant;

impl<'d> Frame<'d, '_> {
    pub(crate) fn encode_taa(
        &self,
        encoder: &mut crate::gpu::CommandEncoder<'d>,
        mut working: SharedTexture<'d>,
        options: TaaOptions,
    ) -> Result<SharedTexture<'d>> {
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
    pub(crate) fn ensure_unique_working(
        &self,
        encoder: &mut crate::gpu::CommandEncoder<'d>,
        working: &mut SharedTexture<'d>,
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
    /// buffers and plane scenes that must stay alive until after submit.
    #[expect(clippy::type_complexity)]
    pub(crate) fn encode_ops(
        &mut self,
    ) -> Result<(
        crate::gpu::CommandEncoder<'d>,
        SharedTexture<'d>,
        crate::gpu::BindlessId<'d>,
        [u32; 2],
        (Vec<Buffer<'d>>, Vec<Box<PlaneScene<'d>>>),
    )> {
        let [w, h] = self.desc.size;
        let mut working = self.acquire("ephekta-working", self.desc.size)?;
        let working_id = working
            .texture()
            .bindless_id(ResourceAccess::Write, 0)
            .ok_or(Error::MissingBindlessId("working"))?;

        let mut encoder = crate::gpu::encoder(&self.fx.device, Some("ephekta-frame"));
        {
            self.note_pass();
            let pass = crate::gpu::begin_compute(&mut encoder, Some("ephekta-clear"));
            let mut pass = pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::Clear)?);
            pass.set_bindings(&[working_id], ngpu::api::encoder::PushWords::new([w, h]));
            pass.declare_uses(&[ResourceUse::texture(
                working.texture(),
                TextureUse::COMPUTE_STORAGE_WRITE,
            )]);
            self.note_dispatch(w.div_ceil(16), h.div_ceil(16), 1);
            pass.dispatch_workgroups(
                crate::gpu::workgroups(w.div_ceil(16))?,
                crate::gpu::workgroups(h.div_ceil(16))?,
                crate::gpu::workgroups(1)?,
            );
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
        // Plane passes own their images, depth and velocity textures.
        let mut plane_scenes = Vec::new();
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
                FrameOp::Planes(scene) => {
                    working = self.encode_planes(&mut encoder, &scene)?;
                    plane_scenes.push(scene);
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
        Ok((
            encoder,
            working,
            working_read_id,
            final_size,
            (retained, plane_scenes),
        ))
    }

    pub(crate) fn finish_impl(mut self, target: Option<&Texture<'d>>) -> Result<Finished<'d>> {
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

    /// [`crate::Frame::finish`], then wait at most `timeout` for the GPU to
    /// complete it. The returned frame is ready for any consumer.
    ///
    /// # Errors
    ///
    /// As [`crate::Frame::finish`], plus timeout or device loss while waiting.
    /// On timeout the submission is not cancelled, but the output frame
    /// is not returned; prefer [`crate::Frame::finish`] + [`crate::OutputFrame::wait_timeout`]
    /// when a retryable wait is needed.
    pub fn finish_and_wait(self, timeout: Duration) -> Result<OutputFrame<'d>> {
        let queue = self.fx.queue.clone();
        let out = self.finish()?;
        queue.wait_timeout(out.fence, timeout)?;
        Ok(out)
    }
}
