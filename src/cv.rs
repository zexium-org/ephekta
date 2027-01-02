//! Computer-vision kernels as Slang compute passes.
//!
//! Gray conversion, bilinear resize, and Gaussian pyramid
//! generation (slice 1); FAST and Harris corner response maps
//! with non-maximum suppression and top-k point selection
//! (slice 2); pyramidal Lucas-Kanade point tracking (slice 3);
//! affine/perspective warp, remap, separable/box/Gaussian/
//! bilateral/median filters, and morphological dilate/erode/
//! open/close (slice 4); depth flying-pixel removal and
//! dense TSDF integration/raycasting (slice 5); histogram
//! counting/equalization, CLAHE, and Canny edge detection
//! (slice 6); SIFT scale-space detection, description, and
//! brute-force matching (slice 7); integral image,
//! Euclidean distance transform, and connected-component
//! labeling (slice 8), all over ngpu textures.
//!
//! Nothing is read back to the CPU except through the explicit
//! [`GrayImage::read_pixels`] verification path and the point
//! lists of [`Ephekta::cv_detect_points`] and
//! [`Ephekta::cv_track_points`] and the counts of
//! [`Ephekta::cv_histogram`] and the keypoints/descriptors
//! of [`Ephekta::cv_sift_detect_and_compute`] and the labels
//! of [`Ephekta::cv_connected_components`], so the zero-copy
//! property of the compositing pipeline is preserved.
//!
//! Algorithms adapted from kornia-rs
//! (<https://github.com/kornia/kornia-rs>), licensed under the
//! Apache License, Version 2.0. The kernels are rewritten in Slang
//! for ephekta's texture types; the BT.601 luma weights, half-pixel
//! bilinear sampling, the 1-4-6-4-1 pyramid kernel with
//! reflect-101 edges, the FAST segment test, the Harris
//! response, the pyramidal Lucas-Kanade tracker, the warp and
//! remap sampling rules, the filter kernels, and the
//! structuring elements follow the kornia-imgproc reference;
//! the depth validity/flying-pixel rules and the TSDF
//! projective-distance, truncation, running-mean, ray-march,
//! and trilinear-gradient normal math follow kornia-imgproc
//! and kornia-3d; the histogram binning, equalization LUT,
//! CLAHE tile padding/clipping/blend, and the integer Canny
//! pipeline (Sobel, sector NMS, hysteresis) follow
//! kornia-imgproc's histogram, clahe, and canny modules,
//! with float gray values quantized to 256 levels first;
//! the SIFT scale space, extrema refinement, orientation
//! histogram, descriptor voting/clamping, and matcher ratio
//! test follow kornia-imgproc's `features::sift`, with the
//! first octave at input resolution and contrast in gray
//! units; the integral table, the separable parabolic
//! distance transform, and the label-equivalence labeling
//! follow kornia-imgproc's `integral`,
//! `distance_transform`, and `connected_components`
//! modules. See `NOTICE`
//! in the repository root.
//!
//! Gray images are single-channel `R32Float` textures. Response
//! operations submit on the context queue and return immediately;
//! later work on the same queue is ordered after them, exactly
//! like [`crate::Frame::finish`]. Detection, tracking, and
//! histogram counting submit and wait, because the point list
//! or counts are their result; Canny waits per hysteresis
//! sweep batch.

mod canny;
mod depth;
mod detect;
mod enhance;
mod filter;
pub mod reference;
mod region;
mod sift;
mod track;
mod tsdf;
mod warp;

pub use depth::DepthIntrinsics;
pub use detect::{DetectParams, KeyPoint};
pub use filter::MorphShape;
pub use region::{ConnectedComponents, Connectivity};
pub use sift::{
    SIFT_DESCRIPTOR_LEN, SiftFeatures, SiftKeypoint, SiftMatch, SiftOctave, SiftParams, SiftPyramid,
};
pub use track::{TrackParams, TrackedPoint};
pub use tsdf::{RaycastMaps, RaycastParams, TsdfVolume};
pub use warp::{BorderMode, Interpolation};

use std::time::Duration;

use crate::gpu::Texture;
use ngpu::api::encoder::{BufferUse, ResourceUse, TextureUse};
use ngpu::api::resource::{BufferUsage, ResourceAccess, TextureFlags, TextureFormat, TextureKind};

use crate::{Ephekta, Error, PipelineKind, Result};

/// A single-channel gray image on the GPU (`R32Float`).
#[derive(Clone)]
pub struct GrayImage<'d> {
    texture: Texture<'d>,
}

impl<'d> GrayImage<'d> {
    /// Wrap an existing texture. It must be `R32Float`; other
    /// formats are rejected so later kernels can rely on `.r`.
    ///
    /// # Errors
    ///
    /// The texture format is not `R32Float`.
    pub fn from_texture(texture: Texture<'d>) -> Result<Self> {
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
    pub const fn texture(&self) -> &Texture<'d> {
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
    pub fn read_pixels(&self, fx: &Ephekta<'d>) -> Result<Vec<f32>> {
        let [w, h] = self.size();
        let bytes = u64::from(w) * u64::from(h) * 16;
        let staging = crate::gpu::create_buffer(
            &fx.device,
            Some("ephekta-cv-readback"),
            bytes.max(16),
            16,
            BufferUsage::COPY_SRC,
        )?;
        let source_id = self
            .texture
            .bindless_id(ResourceAccess::Read, 0)
            .ok_or(Error::MissingBindlessId("cv gray"))?;
        let output_id = staging
            .bindless_id(ResourceAccess::Write)
            .ok_or(Error::MissingBindlessId("staging"))?;
        let mut encoder = crate::gpu::encoder(&fx.device, Some("ephekta-cv-readback"));
        {
            let pass = crate::gpu::begin_compute(&mut encoder, Some("ephekta-cv-readback"));
            let mut pass = pass.set_pipeline(&fx.pipelines.get(PipelineKind::Readback)?);
            pass.set_bindings(
                &[source_id, output_id],
                ngpu::api::encoder::PushWords::new([w, h]),
            );
            pass.declare_uses(&[
                ResourceUse::texture(&self.texture, TextureUse::COMPUTE_SAMPLED_READ),
                ResourceUse::buffer(&staging, BufferUse::COMPUTE_STORAGE_WRITE),
            ]);
            pass.dispatch_workgroups(
                crate::gpu::workgroups(w.div_ceil(16))?,
                crate::gpu::workgroups(h.div_ceil(16))?,
                crate::gpu::workgroups(1)?,
            );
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

impl<'d> Ephekta<'d> {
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
    pub fn cv_gray(&self, src: &Texture<'d>) -> Result<GrayImage<'d>> {
        self.cv_dispatch(src, [src.width(), src.height()], 0, 0.0, 0)
    }

    /// Bilinear resize of a gray image to `size`, half-pixel
    /// convention (destination pixel centers map into source
    /// space), edges clamped.
    ///
    /// # Errors
    ///
    /// `size` contains zero, or dispatch failure as
    /// [`Self::cv_gray`].
    pub fn cv_resize_gray(&self, src: &GrayImage<'d>, size: [u32; 2]) -> Result<GrayImage<'d>> {
        self.cv_dispatch(&src.texture, size, 1, 0.0, 0)
    }

    /// One Gaussian pyramid step: 1-4-6-4-1 kernel, reflect-101
    /// edges, decimated by two. Output size is
    /// `ceil(size / 2)` per axis.
    ///
    /// # Errors
    ///
    /// Dispatch failure as [`Self::cv_gray`].
    pub fn cv_pyr_down(&self, src: &GrayImage<'d>) -> Result<GrayImage<'d>> {
        let [w, h] = src.size();
        self.cv_dispatch(&src.texture, [w.div_ceil(2), h.div_ceil(2)], 2, 0.0, 0)
    }

    /// Gaussian pyramid of `levels` images including `src` itself
    /// as level 0 (a cheap texture clone). Generation stops early
    /// at 1x1, so fewer than `levels` images may be returned;
    /// `levels == 0` returns an empty vector.
    ///
    /// # Errors
    ///
    /// Dispatch failure as [`Self::cv_gray`].
    pub fn cv_gaussian_pyramid(
        &self,
        src: &GrayImage<'d>,
        levels: u32,
    ) -> Result<Vec<GrayImage<'d>>> {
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

    /// FAST corner response map of a gray image, same size as
    /// `src`: zero within 3 pixels of the border, zero unless at
    /// least `arc_length` consecutive pixels of the 16-pixel
    /// Bresenham ring (radius 3) are all brighter than
    /// `center + threshold` or all darker than
    /// `center - threshold`, else the sum of absolute ring
    /// differences (the kornia-imgproc score). Feed the map to
    /// [`Self::cv_detect_points`] for points.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCv`] for a non-finite or non-positive
    /// `threshold` or an `arc_length` outside 1..=16; dispatch
    /// failure as [`Self::cv_gray`] otherwise.
    pub fn cv_fast_response(
        &self,
        src: &GrayImage<'d>,
        threshold: f32,
        arc_length: u32,
    ) -> Result<GrayImage<'d>> {
        if !threshold.is_finite() || threshold <= 0.0 {
            return Err(Error::InvalidCv("FAST threshold must be positive"));
        }
        if !(1..=16).contains(&arc_length) {
            return Err(Error::InvalidCv("FAST arc length must be in 1..=16"));
        }
        self.cv_dispatch(&src.texture, src.size(), 3, threshold, arc_length)
    }

    /// Harris corner response map of a gray image, same size as
    /// `src`: Sobel gradients scaled by 1/8, 3x3 structure-tensor
    /// box sum, then `max(0, det - k * trace^2)`; zero on the
    /// 1-pixel border. `k` is conventionally 0.04..=0.06. Feed
    /// the map to [`Self::cv_detect_points`] for points.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCv`] for a non-finite `k`; dispatch
    /// failure as [`Self::cv_gray`] otherwise.
    pub fn cv_harris_response(&self, src: &GrayImage<'d>, k: f32) -> Result<GrayImage<'d>> {
        if !k.is_finite() {
            return Err(Error::InvalidCv("Harris k must be finite"));
        }
        self.cv_dispatch(&src.texture, src.size(), 4, k, 0)
    }

    fn cv_dispatch(
        &self,
        src: &Texture<'d>,
        size: [u32; 2],
        mode: u32,
        param: f32,
        aux: u32,
    ) -> Result<GrayImage<'d>> {
        if size[0] == 0 || size[1] == 0 {
            return Err(Error::InvalidSize(size));
        }
        let dst = crate::gpu::create_texture(
            &self.device,
            Some("ephekta-cv-gray"),
            [size[0], size[1]],
            TextureFormat::R32Float,
            TextureKind::DirectInterpolated,
            TextureFlags::COPY_SRC,
            1,
        )?;
        let dst_id = dst
            .bindless_id(ResourceAccess::Write, 0)
            .ok_or(Error::MissingBindlessId("cv dst"))?;
        let src_id = src
            .bindless_id(ResourceAccess::Read, 0)
            .ok_or(Error::MissingBindlessId("cv src"))?;
        let pipeline = self.pipelines.get(PipelineKind::Cv)?;
        let mut encoder = crate::gpu::encoder(&self.device, Some("ephekta-cv"));
        {
            let pass = crate::gpu::begin_compute(&mut encoder, Some("ephekta-cv"));
            let mut pass = pass.set_pipeline(&pipeline);
            pass.set_bindings(
                &[dst_id, src_id],
                ngpu::api::encoder::PushWords::new([
                    size[0],
                    size[1],
                    src.width(),
                    src.height(),
                    mode,
                    param.to_bits(),
                    aux,
                ]),
            );
            pass.declare_uses(&[
                ResourceUse::texture(&dst, TextureUse::COMPUTE_STORAGE_WRITE),
                ResourceUse::texture(src, TextureUse::COMPUTE_SAMPLED_READ),
            ]);
            pass.dispatch_workgroups(
                crate::gpu::workgroups(size[0].div_ceil(16))?,
                crate::gpu::workgroups(size[1].div_ceil(16))?,
                crate::gpu::workgroups(1)?,
            );
        }
        let _ = self.queue.submit([encoder.finish()?])?;
        Ok(GrayImage { texture: dst })
    }
}
