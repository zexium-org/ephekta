use crate::gpu::{Buffer, Texture};
use crate::graph::Pass;
use crate::{
    Error, Frame, Output, PipelineKind, PlanarOutputDesc, Range, Result, SCRATCH_POOL_BUDGET,
    ScratchBuffer, SharedTexture, SubmissionIndex, ToneMap, Transfer, WorkingSpace,
    chroma_siting_code, geometry, matrix_code, planar_plane_mode, primaries_code, transfer_code,
};
use ngpu::api::encoder::{BufferUse, ResourceUse, TextureUse};
use ngpu::api::resource::{BufferUsage, ResourceAccess};

impl<'d> Frame<'d, '_> {
    pub(crate) fn encode_output(
        &mut self,
        encoder: &mut crate::gpu::CommandEncoder<'d>,
        working: &SharedTexture<'d>,
        working_read_id: crate::gpu::BindlessId<'d>,
        size: [u32; 2],
    ) -> Result<SharedTexture<'d>> {
        let out = self.acquire("ephekta-output", size)?;
        self.encode_output_to(encoder, working, working_read_id, out.texture(), size)?;
        Ok(out)
    }

    /// Output conversion pass into a caller-owned texture. Also used
    /// for `Output::Linear` (shader code 3, passthrough) when the
    /// destination is not the pooled working texture itself.
    pub(crate) fn encode_output_to(
        &mut self,
        encoder: &mut crate::gpu::CommandEncoder<'d>,
        working: &SharedTexture<'d>,
        working_read_id: crate::gpu::BindlessId<'d>,
        target: &Texture<'d>,
        size: [u32; 2],
    ) -> Result<()> {
        let [w, h] = size;
        self.graph.push(Pass::Output);
        let out_id = target
            .bindless_id(ResourceAccess::Write, 0)
            .ok_or(Error::MissingBindlessId("output"))?;
        self.note_pass();
        let pass = crate::gpu::begin_compute(&mut *encoder, Some("ephekta-output"));
        let mut pass = pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::Output)?);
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
        pass.set_bindings(
            &[out_id, working_read_id],
            ngpu::api::encoder::PushWords::new(words),
        );
        pass.declare_uses(&[
            ResourceUse::texture(target, TextureUse::COMPUTE_STORAGE_WRITE),
            ResourceUse::texture(working.texture(), TextureUse::COMPUTE_SAMPLED_READ),
        ]);
        self.note_dispatch(w.div_ceil(16), h.div_ceil(16), 1);
        pass.dispatch_workgroups(
            crate::gpu::workgroups(w.div_ceil(16))?,
            crate::gpu::workgroups(h.div_ceil(16))?,
            crate::gpu::workgroups(1)?,
        );
        Ok(())
    }

    /// Planar encode passes: one dispatch per plane into `planes`.
    pub(crate) fn encode_planar(
        &mut self,
        encoder: &mut crate::gpu::CommandEncoder<'d>,
        working: &SharedTexture<'d>,
        working_read_id: crate::gpu::BindlessId<'d>,
        desc: PlanarOutputDesc,
        planes: &[Texture<'d>],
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
            self.fx.queue.write_buffer_sync(&params, 0, &raw)?;
            let plane_id = plane
                .bindless_id(ResourceAccess::Write, 0)
                .ok_or(Error::MissingBindlessId("planar plane"))?;
            let params_id = Self::buffer_id(&params, ResourceAccess::Read, "planar params")?;
            self.note_pass();
            let pass = crate::gpu::begin_compute(&mut *encoder, Some("ephekta-planar"));
            let mut pass = pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::Planar)?);
            pass.set_bindings(
                &[plane_id, working_read_id, params_id],
                ngpu::api::encoder::PushWords::EMPTY,
            );
            pass.declare_uses(&[
                ResourceUse::texture(plane, TextureUse::COMPUTE_STORAGE_WRITE),
                ResourceUse::texture(working.texture(), TextureUse::COMPUTE_SAMPLED_READ),
                ResourceUse::buffer(&params, BufferUse::COMPUTE_STORAGE_READ),
            ]);
            self.note_dispatch(plane.width().div_ceil(16), plane.height().div_ceil(16), 1);
            pass.dispatch_workgroups(
                crate::gpu::workgroups(plane.width().div_ceil(16))?,
                crate::gpu::workgroups(plane.height().div_ceil(16))?,
                crate::gpu::workgroups(1)?,
            );
        }
        Ok(())
    }

    /// Scratch buffer of at least `bytes`, reused from the pool when a
    /// completed entry fits (best fit, same element stride); otherwise
    /// newly created. Either way it is held by this frame until submit
    /// and then returned to the pool tagged with the frame's fence, so
    /// buffers are never shared between passes of one frame nor reused
    /// while an earlier frame may still read them.
    pub(crate) fn storage_buffer(
        &self,
        label: &'static str,
        bytes: u64,
        stride: u32,
    ) -> Result<Buffer<'d>> {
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
                crate::gpu::create_buffer(
                    &self.fx.device,
                    Some(label),
                    bytes,
                    stride,
                    BufferUsage::COPY_SRC,
                )?,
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
    pub(crate) fn release_scratch(&self, fence: SubmissionIndex<'d>) {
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

    pub(crate) fn buffer_id(
        buffer: &crate::gpu::Buffer<'d>,
        access: ResourceAccess,
        label: &'static str,
    ) -> Result<crate::gpu::BindlessId<'d>> {
        buffer
            .bindless_id(access)
            .ok_or(Error::MissingBindlessId(label))
    }

    #[expect(clippy::too_many_lines)]
    pub(crate) fn encode_geometry(
        &self,
        encoder: &mut crate::gpu::CommandEncoder<'d>,
        working: &SharedTexture<'d>,
        batch: &geometry::InstanceBatch<'d>,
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
        self.fx.queue.write_buffer_sync(&instances, 0, &packed)?;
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

        crate::gpu::clear_buffer(&mut *encoder, &counter)?;
        crate::gpu::clear_buffer(&mut *encoder, &tile_count)?;
        {
            self.note_pass();
            let pass = crate::gpu::begin_compute(&mut *encoder, Some("ephekta-geom"));
            let mut pass = pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::GeomCull)?);
            pass.set_bindings(
                &[inst_id, vis_id, counter_id],
                ngpu::api::encoder::PushWords::new([count, w, h]),
            );
            pass.declare_uses(&[
                ResourceUse::buffer(&instances, BufferUse::COMPUTE_STORAGE_READ),
                ResourceUse::buffer(&visible, BufferUse::COMPUTE_STORAGE_WRITE),
                ResourceUse::buffer(&counter, BufferUse::COMPUTE_STORAGE_WRITE),
            ]);
            self.note_dispatch(groups, 1, 1);
            pass.dispatch_workgroups(
                crate::gpu::workgroups(groups)?,
                crate::gpu::workgroups(1)?,
                crate::gpu::workgroups(1)?,
            );

            let mut pass = pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::GeomBinCount)?);
            pass.set_bindings(
                &[inst_id, vis_id, counter_id, count_id],
                ngpu::api::encoder::PushWords::new([count, w, h]),
            );
            pass.declare_uses(&[
                ResourceUse::buffer(&instances, BufferUse::COMPUTE_STORAGE_READ),
                ResourceUse::buffer(&visible, BufferUse::COMPUTE_STORAGE_READ),
                ResourceUse::buffer(&counter, BufferUse::COMPUTE_STORAGE_READ),
                ResourceUse::buffer(&tile_count, BufferUse::COMPUTE_STORAGE_WRITE),
            ]);
            self.note_dispatch(groups, 1, 1);
            pass.dispatch_workgroups(
                crate::gpu::workgroups(groups)?,
                crate::gpu::workgroups(1)?,
                crate::gpu::workgroups(1)?,
            );

            let mut pass = pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::GeomScan)?);
            pass.set_bindings(
                &[count_id, start_id],
                ngpu::api::encoder::PushWords::new([tiles]),
            );
            pass.declare_uses(&[
                ResourceUse::buffer(&tile_count, BufferUse::COMPUTE_STORAGE_WRITE),
                ResourceUse::buffer(&tile_start, BufferUse::COMPUTE_STORAGE_WRITE),
            ]);
            self.note_dispatch(1, 1, 1);
            pass.dispatch_workgroups(
                crate::gpu::workgroups(1)?,
                crate::gpu::workgroups(1)?,
                crate::gpu::workgroups(1)?,
            );

            let mut pass = pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::GeomBinFill)?);
            pass.set_bindings(
                &[inst_id, vis_id, counter_id, count_id, start_id, list_id],
                ngpu::api::encoder::PushWords::new([count, w, h, capacity_u32]),
            );
            pass.declare_uses(&[
                ResourceUse::buffer(&instances, BufferUse::COMPUTE_STORAGE_READ),
                ResourceUse::buffer(&visible, BufferUse::COMPUTE_STORAGE_READ),
                ResourceUse::buffer(&counter, BufferUse::COMPUTE_STORAGE_READ),
                ResourceUse::buffer(&tile_count, BufferUse::COMPUTE_STORAGE_WRITE),
                ResourceUse::buffer(&tile_start, BufferUse::COMPUTE_STORAGE_READ),
                ResourceUse::buffer(&tile_list, BufferUse::COMPUTE_STORAGE_WRITE),
            ]);
            self.note_dispatch(groups, 1, 1);
            pass.dispatch_workgroups(
                crate::gpu::workgroups(groups)?,
                crate::gpu::workgroups(1)?,
                crate::gpu::workgroups(1)?,
            );

            let atlas = batch.atlas.as_ref().unwrap_or_else(|| working.texture());
            let atlas_id = atlas
                .bindless_id(ResourceAccess::Read, 0)
                .ok_or(Error::MissingBindlessId("atlas"))?;
            let mut pass = pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::GeomRaster)?);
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
                ngpu::api::encoder::PushWords::new([
                    w,
                    h,
                    capacity_u32,
                    atlas.width(),
                    atlas.height(),
                ]),
            );
            pass.declare_uses(&[
                ResourceUse::texture(accum.texture(), TextureUse::COMPUTE_STORAGE_WRITE),
                ResourceUse::texture(reveal.texture(), TextureUse::COMPUTE_STORAGE_WRITE),
                ResourceUse::buffer(&instances, BufferUse::COMPUTE_STORAGE_READ),
                ResourceUse::buffer(&tile_count, BufferUse::COMPUTE_STORAGE_READ),
                ResourceUse::buffer(&tile_start, BufferUse::COMPUTE_STORAGE_READ),
                ResourceUse::buffer(&tile_list, BufferUse::COMPUTE_STORAGE_READ),
                ResourceUse::texture(atlas, TextureUse::COMPUTE_SAMPLED_READ),
            ]);
            self.note_dispatch(w.div_ceil(16), h.div_ceil(16), 1);
            pass.dispatch_workgroups(
                crate::gpu::workgroups(w.div_ceil(16))?,
                crate::gpu::workgroups(h.div_ceil(16))?,
                crate::gpu::workgroups(1)?,
            );

            let mut pass = pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::GeomResolve)?);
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
                ngpu::api::encoder::PushWords::new([w, h]),
            );
            pass.declare_uses(&[
                ResourceUse::texture(working.texture(), TextureUse::COMPUTE_STORAGE_WRITE),
                ResourceUse::texture(accum.texture(), TextureUse::COMPUTE_SAMPLED_READ),
                ResourceUse::texture(reveal.texture(), TextureUse::COMPUTE_SAMPLED_READ),
            ]);
            self.note_dispatch(w.div_ceil(16), h.div_ceil(16), 1);
            pass.dispatch_workgroups(
                crate::gpu::workgroups(w.div_ceil(16))?,
                crate::gpu::workgroups(h.div_ceil(16))?,
                crate::gpu::workgroups(1)?,
            );
        }
        Ok(())
    }

    /// Size of the finished frame: the upscale target when recorded,
    /// otherwise the frame size.
    pub(crate) const fn final_size(&self) -> [u32; 2] {
        self.current_size
    }
}
