use crate::gpu::Texture;
use crate::{Effect, Error, Frame, PipelineKind, Result, SharedTexture};
use ngpu::api::encoder::{BufferUse, ResourceUse, TextureUse};
use ngpu::api::resource::{ResourceAccess, TextureFlags, TextureFormat, TextureKind};
use std::sync::Arc;

impl<'d> Frame<'d, '_> {
    pub(crate) fn acquire(&self, label: &'static str, size: [u32; 2]) -> Result<SharedTexture<'d>> {
        let texture = crate::gpu::acquire_pooled(
            &self.fx.pool,
            Some(label),
            [size[0].max(1), size[1].max(1)],
            TextureFormat::Rgba16Float,
            TextureKind::DirectInterpolated,
            TextureFlags::COPY_SRC,
            1,
        )?;
        let mut stats = self.stats.borrow_mut();
        stats.pooled_textures_acquired += 1;
        // Rgba16Float: 8 bytes per pixel, matching pool accounting.
        stats.pooled_texture_bytes_acquired +=
            u64::from(size[0].max(1)) * u64::from(size[1].max(1)) * 8;
        Ok(Arc::new(texture))
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) fn encode_post_pass(
        &self,
        encoder: &mut crate::gpu::CommandEncoder<'d>,
        dst: &SharedTexture<'d>,
        dst_size: [u32; 2],
        src: &Texture<'d>,
        aux: &Texture<'d>,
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
        self.fx.queue.write_buffer_sync(&params_buf, 0, &raw)?;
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
        self.fx.queue.write_buffer_sync(&lut_buf, 0, &raw)?;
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
        let pass = crate::gpu::begin_compute(&mut *encoder, Some("ephekta-post"));
        let mut pass = pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::Post)?);
        pass.set_bindings(
            &[
                dst_id,
                src_id,
                aux_id,
                Self::buffer_id(&params_buf, ResourceAccess::Read, "post params")?,
                Self::buffer_id(&lut_buf, ResourceAccess::Read, "post lut")?,
            ],
            ngpu::api::encoder::PushWords::new([
                dst_size[0],
                dst_size[1],
                src.width(),
                src.height(),
                aux.width(),
                aux.height(),
                mode,
            ]),
        );
        pass.declare_uses(&[
            ResourceUse::texture(dst.texture(), TextureUse::COMPUTE_STORAGE_WRITE),
            ResourceUse::texture(src, TextureUse::COMPUTE_SAMPLED_READ),
            ResourceUse::texture(aux, TextureUse::COMPUTE_SAMPLED_READ),
            ResourceUse::buffer(&params_buf, BufferUse::COMPUTE_STORAGE_READ),
            ResourceUse::buffer(&lut_buf, BufferUse::COMPUTE_STORAGE_READ),
        ]);
        self.note_dispatch(dst_size[0].div_ceil(16), dst_size[1].div_ceil(16), 1);
        pass.dispatch_workgroups(
            crate::gpu::workgroups(dst_size[0].div_ceil(16))?,
            crate::gpu::workgroups(dst_size[1].div_ceil(16))?,
            crate::gpu::workgroups(1)?,
        );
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
    pub(crate) fn apply_effect(
        &self,
        encoder: &mut crate::gpu::CommandEncoder<'d>,
        working: SharedTexture<'d>,
        effect: &Effect<'d>,
    ) -> Result<SharedTexture<'d>> {
        let size = [working.texture().width(), working.texture().height()];
        let mut simple =
            |mode: u32, params: &[[f32; 4]], aux: Option<&Texture<'d>>, lut: &[[f32; 3]]| {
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
                let mut chain: Vec<(SharedTexture<'d>, [u32; 2])> = vec![(extract, size)];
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
}
