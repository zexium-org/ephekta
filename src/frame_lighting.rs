use crate::graph::Pass;
use crate::{
    Error, Frame, FrameOp, Light, LightingOptions, LitQuad, PipelineKind, Result, ShadowMode,
    SharedTexture, lighting,
};
use ngpu::api::{Access, ResourceAccess, ResourceUse, Texture};
use std::sync::Arc;

impl Frame<'_> {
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
    ) -> Result<ngpu::api::Buffer> {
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
    pub(crate) fn encode_lighting(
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

    pub(crate) fn build_tlas(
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
    pub(crate) fn encode_temporal(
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
}
