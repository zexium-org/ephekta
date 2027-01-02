//! Depth-image processing (slice 5): flying-pixel flagging
//! and masked invalidation, plus the pinhole intrinsics the
//! TSDF kernels share.
//!
//! Depth images are [`GrayImage`]s in metres. A sample is a
//! measurement iff it is finite and positive; `0`, negative
//! values, infinities, and NaN are missing — the validity
//! rule of kornia-imgproc's depth module, adapted from
//! kornia-rs (<https://github.com/kornia/kornia-rs>), licensed
//! under the Apache License, Version 2.0; see `NOTICE` in the
//! repository root.

use ngpu::api::encoder::{ResourceUse, TextureUse};
use ngpu::api::resource::ResourceAccess;

use super::GrayImage;
use crate::{Ephekta, Error, PipelineKind, Result};

/// Pinhole camera intrinsics: pixel `(x, y)` has its centre
/// at `(x, y)`, and a camera-frame point `(X, Y, Z)` projects
/// to `(fx * X / Z + cx, fy * Y / Z + cy)`. The depth image
/// must already be undistorted.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct DepthIntrinsics {
    pub fx: f32,
    pub fy: f32,
    pub cx: f32,
    pub cy: f32,
}

impl DepthIntrinsics {
    #[must_use]
    pub const fn new(fx: f32, fy: f32, cx: f32, cy: f32) -> Self {
        Self { fx, fy, cx, cy }
    }

    pub(crate) fn validate(self) -> Result<Self> {
        if !self.fx.is_finite() || self.fx == 0.0 || !self.fy.is_finite() || self.fy == 0.0 {
            return Err(Error::InvalidCv(
                "focal lengths must be finite and non-zero",
            ));
        }
        if !self.cx.is_finite() || !self.cy.is_finite() {
            return Err(Error::InvalidCv("principal point must be finite"));
        }
        Ok(self)
    }
}

impl<'d> Ephekta<'d> {
    /// Flag flying pixels in a depth image: valid samples
    /// that disagree with the valid samples around them.
    ///
    /// For every valid pixel `d`, let `n` be the number of
    /// valid samples in its 3x3 window (itself included,
    /// borders replicated) and `m` their upper median (rank
    /// `n / 2` of the sorted valid samples). The pixel is
    /// flagged (`1.0` in the returned mask) when
    /// `n < min_valid` or
    /// `|d - m| > max(abs_threshold, rel_threshold * d)`;
    /// every other pixel, invalid ones included, gets `0.0`.
    /// A clean step between two surfaces flags nothing; a
    /// mixed measurement between them, or a one-pixel spike,
    /// is flagged. Feed the mask to
    /// [`Self::cv_depth_invalidate`] to remove the pixels.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCv`] for a NaN or negative threshold
    /// (either would silently disable the deviation test);
    /// `f32::INFINITY` in either threshold is allowed and
    /// disables that half of the test. Dispatch failure
    /// otherwise.
    pub fn cv_depth_flying_pixel_mask(
        &self,
        src: &GrayImage<'d>,
        abs_threshold: f32,
        rel_threshold: f32,
        min_valid: u32,
    ) -> Result<GrayImage<'d>> {
        if abs_threshold.is_nan()
            || abs_threshold < 0.0
            || rel_threshold.is_nan()
            || rel_threshold < 0.0
        {
            return Err(Error::InvalidCv(
                "depth thresholds must not be NaN or negative",
            ));
        }
        self.cv_depth_dispatch(
            src,
            src,
            0,
            abs_threshold.to_bits(),
            rel_threshold.to_bits(),
            min_valid,
        )
    }

    /// Remove flagged pixels from a depth image: the result
    /// is `src` with every pixel whose `mask` value is
    /// non-zero replaced by NaN. Unmasked pixels are copied
    /// unchanged, so an input hole keeps its original
    /// encoding.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCv`] when the mask size differs from
    /// the depth size; dispatch failure otherwise.
    pub fn cv_depth_invalidate(
        &self,
        src: &GrayImage<'d>,
        mask: &GrayImage<'d>,
    ) -> Result<GrayImage<'d>> {
        if mask.size() != src.size() {
            return Err(Error::InvalidCv("depth mask must have the depth size"));
        }
        self.cv_depth_dispatch(src, mask, 1, 0, 0, 0)
    }

    fn cv_depth_dispatch(
        &self,
        src: &GrayImage<'d>,
        mask: &GrayImage<'d>,
        mode: u32,
        abs_bits: u32,
        rel_bits: u32,
        min_valid: u32,
    ) -> Result<GrayImage<'d>> {
        let size = src.size();
        let dst = self.cv_create_gray(size)?;
        let dst_id = dst
            .texture
            .bindless_id(ResourceAccess::Write, 0)
            .ok_or(Error::MissingBindlessId("cv depth dst"))?;
        let src_id = src
            .texture
            .bindless_id(ResourceAccess::Read, 0)
            .ok_or(Error::MissingBindlessId("cv depth src"))?;
        let mask_id = mask
            .texture
            .bindless_id(ResourceAccess::Read, 0)
            .ok_or(Error::MissingBindlessId("cv depth mask"))?;
        let pipeline = self.pipelines.get(PipelineKind::CvDepth)?;
        let mut encoder = crate::gpu::encoder(&self.device, Some("ephekta-cv-depth"));
        {
            let pass = crate::gpu::begin_compute(&mut encoder, Some("ephekta-cv-depth"));
            let mut pass = pass.set_pipeline(&pipeline);
            pass.set_bindings(
                &[dst_id, src_id, mask_id],
                ngpu::api::encoder::PushWords::new([
                    size[0], size[1], mode, abs_bits, rel_bits, min_valid,
                ]),
            );
            pass.declare_uses(&[
                ResourceUse::texture(&dst.texture, TextureUse::COMPUTE_STORAGE_WRITE),
                ResourceUse::texture(&src.texture, TextureUse::COMPUTE_SAMPLED_READ),
                ResourceUse::texture(&mask.texture, TextureUse::COMPUTE_SAMPLED_READ),
            ]);
            pass.dispatch_workgroups(
                crate::gpu::workgroups(size[0].div_ceil(16))?,
                crate::gpu::workgroups(size[1].div_ceil(16))?,
                crate::gpu::workgroups(1)?,
            );
        }
        let _ = self.queue.submit([encoder.finish()?])?;
        Ok(dst)
    }
}
