use crate::gpu::Texture;
use crate::graph::Pass;
use crate::{
    Error, Frame, FrameOp, Light, LightingOptions, LitQuad, PipelineKind, Result, ShadowMode,
    SharedTexture, lighting,
};
use ngpu::api::encoder::{BufferUse, ResourceUse, TextureUse};
use ngpu::api::resource::ResourceAccess;
use std::sync::Arc;

impl<'d> Frame<'d, '_> {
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

    pub(crate) fn packed_buffer(
        &self,
        label: &'static str,
        lanes: &[[f32; 4]],
    ) -> Result<crate::gpu::Buffer<'d>> {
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
        self.fx.queue.write_buffer_sync(&buffer, 0, &raw)?;
        Ok(buffer)
    }

    #[expect(clippy::too_many_lines)]
    pub(crate) fn encode_lighting(
        &self,
        encoder: &mut crate::gpu::CommandEncoder<'d>,
        working: SharedTexture<'d>,
        scene: &lighting::LightingScene,
    ) -> Result<SharedTexture<'d>> {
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
            let pass = crate::gpu::begin_compute(&mut *encoder, Some("ephekta-lighting"));
            let mut pass =
                pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::LightVisibility)?);
            pass.set_bindings(
                &[
                    vis.texture()
                        .bindless_id(ResourceAccess::Write, 0)
                        .ok_or(Error::MissingBindlessId("visibility"))?,
                    Self::buffer_id(&quads_buf, ResourceAccess::Read, "lit quads")?,
                ],
                ngpu::api::encoder::PushWords::new([w, h, quad_count]),
            );
            pass.declare_uses(&[
                ResourceUse::texture(vis.texture(), TextureUse::COMPUTE_STORAGE_WRITE),
                ResourceUse::buffer(&quads_buf, BufferUse::COMPUTE_STORAGE_READ),
            ]);
            self.note_dispatch(w.div_ceil(16), h.div_ceil(16), 1);
            pass.dispatch_workgroups(
                crate::gpu::workgroups(w.div_ceil(16))?,
                crate::gpu::workgroups(h.div_ceil(16))?,
                crate::gpu::workgroups(1)?,
            );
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
            ResourceUse::texture(shaded.texture(), TextureUse::COMPUTE_STORAGE_WRITE),
            ResourceUse::texture(vis.texture(), TextureUse::COMPUTE_SAMPLED_READ),
            ResourceUse::texture(working.texture(), TextureUse::COMPUTE_SAMPLED_READ),
            ResourceUse::buffer(&quads_buf, BufferUse::COMPUTE_STORAGE_READ),
            ResourceUse::buffer(&lights_buf, BufferUse::COMPUTE_STORAGE_READ),
            ResourceUse::buffer(&params_buf, BufferUse::COMPUTE_STORAGE_READ),
        ];
        match scene.options.shadow_mode {
            ShadowMode::Analytic => {
                self.note_pass();
                let pass = crate::gpu::begin_compute(&mut *encoder, Some("ephekta-shade"));
                let mut pass = pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::LightShade)?);
                pass.set_bindings(
                    &shade_ids[..],
                    ngpu::api::encoder::PushWords::new([w, h, quad_count, light_count, samples]),
                );
                pass.declare_uses(&shade_uses);
                self.note_dispatch(w.div_ceil(16), h.div_ceil(16), 1);
                pass.dispatch_workgroups(
                    crate::gpu::workgroups(w.div_ceil(16))?,
                    crate::gpu::workgroups(h.div_ceil(16))?,
                    crate::gpu::workgroups(1)?,
                );
            }
            ShadowMode::RayQuery => {
                // Compile (first use only) before encoding the AS
                // builds, so a shader failure leaves the encoder
                // untouched.
                let pipeline = self.fx.pipelines.get(PipelineKind::LightShadeRt)?;
                let tlas = self.build_tlas(encoder, scene)?;
                let tlas_id = tlas
                    .bindless_id()
                    .ok_or(Error::MissingBindlessId("tlas"))?
                    .erase_kind();
                let mut ids = vec![tlas_id];
                ids.extend_from_slice(&shade_ids);
                self.note_pass();
                let pass = crate::gpu::begin_compute(&mut *encoder, Some("ephekta-shade-rt"));
                let mut pass = pass.set_pipeline(&pipeline);
                pass.set_bindings(
                    &ids[..],
                    ngpu::api::encoder::PushWords::new([w, h, quad_count, light_count, samples]),
                );
                pass.declare_uses(&shade_uses);
                self.note_dispatch(w.div_ceil(16), h.div_ceil(16), 1);
                pass.dispatch_workgroups(
                    crate::gpu::workgroups(w.div_ceil(16))?,
                    crate::gpu::workgroups(h.div_ceil(16))?,
                    crate::gpu::workgroups(1)?,
                );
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
            let pass = crate::gpu::begin_compute(&mut *encoder, Some("ephekta-temporal"));
            let mut pass = pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::LightTemporal)?);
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
                ngpu::api::encoder::PushWords::new([w, h, scene.options.temporal_alpha.to_bits()]),
            );
            pass.declare_uses(&[
                ResourceUse::texture(dst.texture(), TextureUse::COMPUTE_STORAGE_WRITE),
                ResourceUse::texture(current.texture(), TextureUse::COMPUTE_SAMPLED_READ),
                ResourceUse::texture(history.texture(), TextureUse::COMPUTE_SAMPLED_READ),
                ResourceUse::texture(vis.texture(), TextureUse::COMPUTE_SAMPLED_READ),
                ResourceUse::texture(history_vis.texture(), TextureUse::COMPUTE_SAMPLED_READ),
            ]);
            self.note_dispatch(w.div_ceil(16), h.div_ceil(16), 1);
            pass.dispatch_workgroups(
                crate::gpu::workgroups(w.div_ceil(16))?,
                crate::gpu::workgroups(h.div_ceil(16))?,
                crate::gpu::workgroups(1)?,
            );
            current = dst;
        }
        for iteration in 0..scene.options.denoise_iterations {
            let dst = self.acquire("ephekta-atrous", [w, h])?;
            self.note_pass();
            let pass = crate::gpu::begin_compute(&mut *encoder, Some("ephekta-atrous"));
            let mut pass = pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::LightAtrous)?);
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
                ngpu::api::encoder::PushWords::new([w, h, 1u32 << iteration]),
            );
            pass.declare_uses(&[
                ResourceUse::texture(dst.texture(), TextureUse::COMPUTE_STORAGE_WRITE),
                ResourceUse::texture(current.texture(), TextureUse::COMPUTE_SAMPLED_READ),
                ResourceUse::texture(vis.texture(), TextureUse::COMPUTE_SAMPLED_READ),
            ]);
            self.note_dispatch(w.div_ceil(16), h.div_ceil(16), 1);
            pass.dispatch_workgroups(
                crate::gpu::workgroups(w.div_ceil(16))?,
                crate::gpu::workgroups(h.div_ceil(16))?,
                crate::gpu::workgroups(1)?,
            );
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

    pub(crate) fn build_tlas(
        &self,
        encoder: &mut crate::gpu::CommandEncoder<'d>,
        scene: &lighting::LightingScene,
    ) -> Result<ngpu::api::accel::Tlas<'d, ngpu::api::accel::AccelRecorded>> {
        use ngpu::api::accel::AccelInstance;
        use ngpu::api::resource::BufferUsage;
        let cap = self
            .fx
            .device
            .capability_accel()
            .ok_or(Error::RayQueryUnsupported)?;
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
        let vertices = crate::gpu::create_buffer_init(
            &self.fx.device,
            Some("ephekta-quad-vertices"),
            &raw,
            12,
            BufferUsage::ACCEL_INPUT,
        )?;
        let blas = self.fx.device.create_blas(
            ngpu::api::device::SlotPolicy::Wait,
            cap,
            &ngpu::api::accel::BlasDesc {
                label: Some("ephekta-quad-blas"),
                max_triangles: std::num::NonZeroU32::MIN.saturating_add(1),
                max_vertices: std::num::NonZeroU32::MIN.saturating_add(5),
                vertex_stride: 12,
            },
        )?;
        let count = u32::try_from(scene.quads.len()).map_err(|_| Error::InvalidLighting)?;
        let max_instances = std::num::NonZeroU32::new(count).ok_or(Error::InvalidLighting)?;
        let tlas = self.fx.device.create_tlas(
            ngpu::api::device::SlotPolicy::Wait,
            cap,
            &ngpu::api::accel::TlasDesc {
                label: Some("ephekta-quad-tlas"),
                max_instances,
            },
        )?;
        let blas = encoder
            .build_blas(
                blas,
                &ngpu::api::encoder::BlasGeometry {
                    vertex_buffer: &vertices,
                    vertex_offset: 0,
                    vertex_count: 6,
                    vertex_stride: 12,
                    index_buffer: None::<&crate::gpu::Buffer<'d>>,
                    index_offset: 0,
                    index_count: 0,
                },
            )
            .map_err(|_| Error::InvalidLighting)?;
        let instances: Result<Vec<AccelInstance<'d, '_>>> = scene
            .quads
            .iter()
            .enumerate()
            .map(|(i, q)| {
                let (c, s) = (q.rotation.cos(), q.rotation.sin());
                Ok(AccelInstance {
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
                    custom_index: ngpu::api::accel::InstanceCustomIndex::try_new(
                        u32::try_from(i).unwrap_or(0),
                    )
                    .ok_or(Error::InvalidLighting)?,
                })
            })
            .collect();
        let instances = instances?;
        encoder
            .build_tlas(tlas, &instances)
            .map_err(|_| Error::InvalidLighting)
    }

    #[must_use]
    pub const fn layer_count(&self) -> usize {
        self.layers_recorded
    }

    /// One temporal-shader pass: mode 0 TAA resolve, mode 1 upscale.
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn encode_temporal(
        &self,
        encoder: &mut crate::gpu::CommandEncoder<'d>,
        dst: &SharedTexture<'d>,
        dst_size: [u32; 2],
        src: &Texture<'d>,
        history: &Texture<'d>,
        mode: u32,
        alpha: f32,
        sharpness: f32,
    ) -> Result<()> {
        self.note_pass();
        let pass = crate::gpu::begin_compute(&mut *encoder, Some("ephekta-temporal"));
        let mut pass = pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::Temporal)?);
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
            ngpu::api::encoder::PushWords::new([
                dst_size[0],
                dst_size[1],
                src.width(),
                src.height(),
                mode,
                alpha.to_bits(),
                sharpness.to_bits(),
            ]),
        );
        pass.declare_uses(&[
            ResourceUse::texture(dst.texture(), TextureUse::COMPUTE_STORAGE_WRITE),
            ResourceUse::texture(src, TextureUse::COMPUTE_SAMPLED_READ),
            ResourceUse::texture(history, TextureUse::COMPUTE_SAMPLED_READ),
        ]);
        self.note_dispatch(dst_size[0].div_ceil(16), dst_size[1].div_ceil(16), 1);
        pass.dispatch_workgroups(
            crate::gpu::workgroups(dst_size[0].div_ceil(16))?,
            crate::gpu::workgroups(dst_size[1].div_ceil(16))?,
            crate::gpu::workgroups(1)?,
        );
        Ok(())
    }
}
