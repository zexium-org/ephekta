//! Computer-vision foundation kernels: gray conversion, bilinear
//! resize, and Gaussian pyramid generation, as Slang compute passes
//! over ngpu textures.
//!
//! This is slice 1 of the CV port: the pixel-parallel base that
//! feature detection (FAST/Harris) and Lucas-Kanade tracking build
//! on. Nothing is read back to the CPU except through the explicit
//! [`GrayImage::read_pixels`] verification path, so the zero-copy
//! property of the compositing pipeline is preserved.
//!
//! Algorithms adapted from kornia-rs
//! (<https://github.com/kornia/kornia-rs>), licensed under the
//! Apache License, Version 2.0. The kernels are rewritten in Slang
//! for ephekta's texture types; the BT.601 luma weights, half-pixel
//! bilinear sampling, and the 1-4-6-4-1 pyramid kernel with
//! reflect-101 edges follow the kornia-imgproc reference. See
//! `NOTICE` in the repository root.
//!
//! Gray images are single-channel `R32Float` textures. Operations
//! submit on the context queue and return immediately; later work
//! on the same queue is ordered after them, exactly like
//! [`crate::Frame::finish`].

use std::time::Duration;

use ngpu::api::{
    Access, BufferDesc, BufferFlags, BufferKind, ResourceAccess, ResourceUse, Texture, TextureDesc,
    TextureFlags, TextureFormat, TextureKind,
};

use crate::{Ephekta, Error, PipelineKind, Result};

/// A single-channel gray image on the GPU (`R32Float`).
#[derive(Clone)]
pub struct GrayImage {
    texture: Texture,
}

impl GrayImage {
    /// Wrap an existing texture. It must be `R32Float`; other
    /// formats are rejected so later kernels can rely on `.r`.
    ///
    /// # Errors
    ///
    /// The texture format is not `R32Float`.
    pub fn from_texture(texture: Texture) -> Result<Self> {
        if texture.format() != TextureFormat::R32Float {
            return Err(Error::InvalidOutputTarget(
                "gray image texture must be R32Float",
            ));
        }
        Ok(Self { texture })
    }

    #[must_use]
    pub fn size(&self) -> [u32; 2] {
        [self.texture.width(), self.texture.height()]
    }

    #[must_use]
    pub const fn texture(&self) -> &Texture {
        &self.texture
    }

    /// Read the gray values back as tightly packed `f32`
    /// (verification / CPU analysis of small images). The readback
    /// is submitted on the same queue after the producing work and
    /// waited on.
    ///
    /// # Errors
    ///
    /// Missing bindless id, submit, or readback failure.
    pub fn read_pixels(&self, fx: &Ephekta) -> Result<Vec<f32>> {
        let [w, h] = self.size();
        let bytes = u64::from(w) * u64::from(h) * 16;
        let staging = fx.device.create_buffer(&BufferDesc {
            label: Some("ephekta-cv-readback"),
            size: bytes.max(16),
            kind: BufferKind::Scattered,
            element_stride: Some(16),
            flags: BufferFlags::COPY_SRC,
        })?;
        let source_id = self
            .texture
            .bindless_id(ResourceAccess::Read, 0)
            .ok_or(Error::MissingBindlessId("cv gray"))?;
        let output_id = staging
            .bindless_id(ResourceAccess::Write)
            .ok_or(Error::MissingBindlessId("staging"))?;
        let mut encoder = fx
            .device
            .create_command_encoder(Some("ephekta-cv-readback"));
        {
            let mut pass = encoder.begin_compute_pass(Some("ephekta-cv-readback"));
            pass.set_pipeline(&fx.pipelines.get(PipelineKind::Readback)?);
            pass.set_bindings(&[source_id, output_id], &[w, h]);
            pass.declare_uses(&[
                ResourceUse::texture(&self.texture, Access::READ | Access::SAMPLED),
                ResourceUse::buffer(&staging, Access::WRITE),
            ]);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }
        let index = fx.queue.submit([encoder.finish()?])?;
        fx.queue.wait_timeout(index, Duration::from_secs(30))?;
        let mut raw = vec![0u8; usize::try_from(bytes).unwrap_or(usize::MAX)];
        fx.queue.read_buffer(&staging, 0, &mut raw)?;
        let (pixels, _) = raw.as_chunks::<16>();
        Ok(pixels
            .iter()
            .map(|chunk| {
                let (words, _) = chunk.as_chunks::<4>();
                words.first().map_or(0.0, |word| f32::from_le_bytes(*word))
            })
            .collect())
    }
}

impl Ephekta {
    /// Convert a color texture to gray with BT.601 luma weights
    /// (`0.299 R + 0.587 G + 0.114 B`), matching kornia-imgproc.
    /// The input is read as-is: no color-space conversion is
    /// applied, so feed it the encoding the analysis expects
    /// (typically the sRGB-encoded preview or the linear working
    /// texture, consistently).
    ///
    /// # Errors
    ///
    /// Missing bindless id, texture creation, pipeline, or submit
    /// failure.
    pub fn cv_gray(&self, src: &Texture) -> Result<GrayImage> {
        self.cv_dispatch(src, [src.width(), src.height()], 0)
    }

    /// Bilinear resize of a gray image to `size`, half-pixel
    /// convention (destination pixel centers map into source
    /// space), edges clamped.
    ///
    /// # Errors
    ///
    /// `size` contains zero, or dispatch failure as
    /// [`Self::cv_gray`].
    pub fn cv_resize_gray(&self, src: &GrayImage, size: [u32; 2]) -> Result<GrayImage> {
        self.cv_dispatch(&src.texture, size, 1)
    }

    /// One Gaussian pyramid step: 1-4-6-4-1 kernel, reflect-101
    /// edges, decimated by two. Output size is
    /// `ceil(size / 2)` per axis.
    ///
    /// # Errors
    ///
    /// Dispatch failure as [`Self::cv_gray`].
    pub fn cv_pyr_down(&self, src: &GrayImage) -> Result<GrayImage> {
        let [w, h] = src.size();
        self.cv_dispatch(&src.texture, [w.div_ceil(2), h.div_ceil(2)], 2)
    }

    /// Gaussian pyramid of `levels` images including `src` itself
    /// as level 0 (a cheap texture clone). Generation stops early
    /// at 1x1, so fewer than `levels` images may be returned;
    /// `levels == 0` returns an empty vector.
    ///
    /// # Errors
    ///
    /// Dispatch failure as [`Self::cv_gray`].
    pub fn cv_gaussian_pyramid(&self, src: &GrayImage, levels: u32) -> Result<Vec<GrayImage>> {
        let mut pyramid = Vec::new();
        if levels == 0 {
            return Ok(pyramid);
        }
        pyramid.push(src.clone());
        while u32::try_from(pyramid.len()).unwrap_or(u32::MAX) < levels {
            let Some(last) = pyramid.last() else { break };
            if last.size() == [1, 1] {
                break;
            }
            let next = self.cv_pyr_down(last)?;
            pyramid.push(next);
        }
        Ok(pyramid)
    }

    fn cv_dispatch(&self, src: &Texture, size: [u32; 2], mode: u32) -> Result<GrayImage> {
        if size[0] == 0 || size[1] == 0 {
            return Err(Error::InvalidSize(size));
        }
        let dst = self.device.create_texture(&TextureDesc {
            label: Some("ephekta-cv-gray"),
            width: size[0],
            height: size[1],
            format: TextureFormat::R32Float,
            kind: TextureKind::DirectInterpolated,
            flags: TextureFlags::COPY_SRC,
            mip_levels: 1,
        })?;
        let dst_id = dst
            .bindless_id(ResourceAccess::Write, 0)
            .ok_or(Error::MissingBindlessId("cv dst"))?;
        let src_id = src
            .bindless_id(ResourceAccess::Read, 0)
            .ok_or(Error::MissingBindlessId("cv src"))?;
        let pipeline = self.pipelines.get(PipelineKind::Cv)?;
        let mut encoder = self.device.create_command_encoder(Some("ephekta-cv"));
        {
            let mut pass = encoder.begin_compute_pass(Some("ephekta-cv"));
            pass.set_pipeline(&pipeline);
            pass.set_bindings(
                &[dst_id, src_id],
                &[size[0], size[1], src.width(), src.height(), mode],
            );
            pass.declare_uses(&[
                ResourceUse::texture(&dst, Access::WRITE),
                ResourceUse::texture(src, Access::READ | Access::SAMPLED),
            ]);
            pass.dispatch_workgroups(size[0].div_ceil(16), size[1].div_ceil(16), 1);
        }
        self.queue.submit([encoder.finish()?])?;
        Ok(GrayImage { texture: dst })
    }
}

/// CPU reference implementations of the CV kernels. GPU tests
/// compare against these; they mirror the shader math exactly
/// (same weights, same sampling convention, same edge handling).
pub mod reference {
    /// BT.601 luma of row-major RGBA pixels.
    #[must_use]
    pub fn gray(pixels: &[[f32; 4]]) -> Vec<f32> {
        pixels
            .iter()
            .map(|px| 0.299f32.mul_add(px[0], 0.587f32.mul_add(px[1], 0.114 * px[2])))
            .collect()
    }

    fn at(src: &[f32], size: [u32; 2], x: i64, y: i64) -> f32 {
        let cx = x.clamp(0, i64::from(size[0]) - 1);
        let cy = y.clamp(0, i64::from(size[1]) - 1);
        let index = usize::try_from(cy * i64::from(size[0]) + cx).unwrap_or(usize::MAX);
        src.get(index).copied().unwrap_or(0.0)
    }

    /// Half-pixel bilinear resize of a row-major gray image.
    /// `src` must hold `src_size[0] * src_size[1]` values.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "image sizes and coordinates fit f64/f32 exactly at CV scales"
    )]
    pub fn resize_bilinear(src: &[f32], src_size: [u32; 2], dst_size: [u32; 2]) -> Vec<f32> {
        let mut dst = Vec::with_capacity((dst_size[0] * dst_size[1]) as usize);
        for y in 0..dst_size[1] {
            for x in 0..dst_size[0] {
                let sx = ((f64::from(x) + 0.5) * f64::from(src_size[0]) / f64::from(dst_size[0])
                    - 0.5)
                    .clamp(0.0, f64::from(src_size[0]) - 1.0);
                let sy = ((f64::from(y) + 0.5) * f64::from(src_size[1]) / f64::from(dst_size[1])
                    - 0.5)
                    .clamp(0.0, f64::from(src_size[1]) - 1.0);
                let (x0, y0) = (sx.floor() as i64, sy.floor() as i64);
                let (fx, fy) = ((sx - x0 as f64) as f32, (sy - y0 as f64) as f32);
                let a = at(src, src_size, x0, y0);
                let b = at(src, src_size, x0 + 1, y0);
                let c = at(src, src_size, x0, y0 + 1);
                let d = at(src, src_size, x0 + 1, y0 + 1);
                dst.push(f32::mul_add(
                    (d - c).mul_add(fx, c) - (b - a).mul_add(fx, a),
                    fy,
                    (b - a).mul_add(fx, a),
                ));
            }
        }
        dst
    }

    const fn reflect_101(index: i64, size: i64) -> i64 {
        if size <= 1 {
            return 0;
        }
        let period = 2 * size - 2;
        let m = index.rem_euclid(period);
        if m < size { m } else { period - m }
    }

    /// One 1-4-6-4-1 pyramid step with reflect-101 edges.
    /// Returns the row-major output and its size,
    /// `ceil(size / 2)` per axis. `src` must hold
    /// `size[0] * size[1]` values.
    #[must_use]
    pub fn pyr_down(src: &[f32], size: [u32; 2]) -> (Vec<f32>, [u32; 2]) {
        const W: [f32; 5] = [1.0, 4.0, 6.0, 4.0, 1.0];
        let dst_size = [size[0].div_ceil(2), size[1].div_ceil(2)];
        let mut dst = Vec::with_capacity((dst_size[0] * dst_size[1]) as usize);
        for y in 0..dst_size[1] {
            for x in 0..dst_size[0] {
                let mut sum = 0.0f32;
                for (j, wy) in W.iter().enumerate() {
                    let sy = reflect_101(
                        2 * i64::from(y) + i64::try_from(j).unwrap_or(0) - 2,
                        i64::from(size[1]),
                    );
                    let mut row = 0.0f32;
                    for (i, wx) in W.iter().enumerate() {
                        let sx = reflect_101(
                            2 * i64::from(x) + i64::try_from(i).unwrap_or(0) - 2,
                            i64::from(size[0]),
                        );
                        row += wx * at(src, size, sx, sy);
                    }
                    sum += wy * row;
                }
                dst.push(sum / 256.0);
            }
        }
        (dst, dst_size)
    }
}
