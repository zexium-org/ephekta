//! Spatial filters over gray images (slice 4): separable
//! convolution with box and Gaussian blurs built on it,
//! bilateral filter, median blur, and morphological
//! dilate/erode/open/close.
//!
//! Algorithms follow kornia-imgproc's `filter` and
//! `morphology` modules; see the shader header for the exact
//! rules. Adapted from kornia-rs
//! (<https://github.com/kornia/kornia-rs>), licensed under the
//! Apache License, Version 2.0; see `NOTICE` in the repository
//! root.

use ngpu::api::encoder::{BufferUse, ResourceUse, TextureUse};
use ngpu::api::resource::{BufferUsage, ResourceAccess};

use super::{BorderMode, GrayImage};
use crate::{Ephekta, Error, PipelineKind, Result};

/// Largest separable kernel length accepted per axis.
const MAX_KERNEL: usize = 127;
/// Largest bilateral / morphology radius accepted. The window
/// is `(2 * radius + 1)^2` taps per pixel, so this bounds the
/// per-pixel work at 1089 taps.
const MAX_RADIUS: u32 = 16;

/// Shape of a morphological structuring element, centered on
/// the pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MorphShape {
    /// The full `(2 * radius + 1)^2` square.
    Box,
    /// The horizontal and vertical center lines.
    Cross,
    /// Rows filled to `round(radius * sqrt(1 - (dy/radius)^2))`
    /// (halves to even), kornia's `ellipse_kernel`.
    Ellipse,
}

impl MorphShape {
    const fn code(self) -> u32 {
        match self {
            Self::Box => 0,
            Self::Cross => 1,
            Self::Ellipse => 2,
        }
    }
}

/// Uniform box taps `1 / (2 * radius + 1)`, kornia's
/// `box_blur_kernel_1d`.
pub(super) fn box_kernel(radius: u32) -> Vec<f32> {
    #[expect(
        clippy::cast_precision_loss,
        reason = "radius is at most 63 by validation"
    )]
    let tap = 1.0 / (2 * radius + 1) as f32;
    vec![tap; (2 * radius + 1) as usize]
}

/// Gaussian taps `exp(-x^2 / (2 sigma^2))` normalized to sum
/// one, kornia's `gaussian_kernel_1d`. A zero radius is `[1]`
/// regardless of sigma.
pub(super) fn gaussian_kernel(radius: u32, sigma: f32) -> Vec<f32> {
    if radius == 0 {
        return vec![1.0];
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "radius is at most 63 by validation"
    )]
    let mut kernel: Vec<f32> = (0..=2 * radius)
        .map(|i| {
            let x = i as f32 - radius as f32;
            (-(x * x) / (2.0 * sigma * sigma)).exp()
        })
        .collect();
    let norm: f32 = kernel.iter().sum();
    for tap in &mut kernel {
        *tap /= norm;
    }
    kernel
}

impl<'d> Ephekta<'d> {
    /// Separable convolution: horizontal `kernel_x` taps then
    /// vertical `kernel_y` taps, anchor `len / 2` per axis
    /// (even lengths included), same size out. Out-of-image
    /// taps read per `border` without renormalizing the
    /// remaining weights.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCv`] for an empty kernel, a kernel
    /// longer than 127 taps, a non-finite tap, or a non-finite
    /// `border_value`; dispatch failure otherwise.
    pub fn cv_separable_filter(
        &self,
        src: &GrayImage<'d>,
        kernel_x: &[f32],
        kernel_y: &[f32],
        border: BorderMode,
        border_value: f32,
    ) -> Result<GrayImage<'d>> {
        for kernel in [kernel_x, kernel_y] {
            if kernel.is_empty() || kernel.len() > MAX_KERNEL {
                return Err(Error::InvalidCv(
                    "separable kernel length must be in 1..=127",
                ));
            }
            if kernel.iter().any(|tap| !tap.is_finite()) {
                return Err(Error::InvalidCv("separable kernel taps must be finite"));
            }
        }
        let horizontal = self.cv_filter_dispatch(
            src,
            0,
            border.code(),
            [0.0, 0.0],
            border_value,
            Some(kernel_x),
            u32::try_from(kernel_x.len()).unwrap_or(u32::MAX),
        )?;
        self.cv_filter_dispatch(
            &horizontal,
            0,
            border.code() | (1 << 16),
            [0.0, 0.0],
            border_value,
            Some(kernel_y),
            u32::try_from(kernel_y.len()).unwrap_or(u32::MAX),
        )
    }

    /// Box blur with a `(2 * radius + 1)^2` uniform window,
    /// through the separable path as in kornia's `box_blur`.
    /// Radius 0 is the identity.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCv`] for a radius above 63 or a
    /// non-finite `border_value`; dispatch failure otherwise.
    pub fn cv_box_blur(
        &self,
        src: &GrayImage<'d>,
        radius: u32,
        border: BorderMode,
        border_value: f32,
    ) -> Result<GrayImage<'d>> {
        if radius > 63 {
            return Err(Error::InvalidCv("box blur radius must be in 0..=63"));
        }
        let kernel = box_kernel(radius);
        self.cv_separable_filter(src, &kernel, &kernel, border, border_value)
    }

    /// Gaussian blur with a `(2 * radius + 1)^2` window and
    /// standard deviation `sigma` (same both axes), through
    /// the separable path as in kornia's `gaussian_blur`.
    /// Radius 0 is the identity.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCv`] for a radius above 63, a
    /// non-positive or non-finite `sigma` (when radius > 0),
    /// or a non-finite `border_value`; dispatch failure
    /// otherwise.
    pub fn cv_gaussian_blur(
        &self,
        src: &GrayImage<'d>,
        radius: u32,
        sigma: f32,
        border: BorderMode,
        border_value: f32,
    ) -> Result<GrayImage<'d>> {
        if radius > 63 {
            return Err(Error::InvalidCv("gaussian radius must be in 0..=63"));
        }
        if radius > 0 && (!sigma.is_finite() || sigma <= 0.0) {
            return Err(Error::InvalidCv("gaussian sigma must be positive"));
        }
        let kernel = gaussian_kernel(radius, sigma);
        self.cv_separable_filter(src, &kernel, &kernel, border, border_value)
    }

    /// Bilateral filter: `(2 * radius + 1)^2` window, weight
    /// `exp(-dist^2 / (2 sigma_space^2) - diff^2 /
    /// (2 sigma_color^2))`, normalized per pixel. Unlike
    /// kornia's u8 filter the sigmas are in gray-value units,
    /// not 0..=255 units.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCv`] for a radius outside 1..=16,
    /// non-positive or non-finite sigmas, or a non-finite
    /// `border_value`; dispatch failure otherwise.
    pub fn cv_bilateral_filter(
        &self,
        src: &GrayImage<'d>,
        radius: u32,
        sigma_color: f32,
        sigma_space: f32,
        border: BorderMode,
        border_value: f32,
    ) -> Result<GrayImage<'d>> {
        if !(1..=MAX_RADIUS).contains(&radius) {
            return Err(Error::InvalidCv("bilateral radius must be in 1..=16"));
        }
        if !sigma_color.is_finite() || sigma_color <= 0.0 {
            return Err(Error::InvalidCv("bilateral sigma_color must be positive"));
        }
        if !sigma_space.is_finite() || sigma_space <= 0.0 {
            return Err(Error::InvalidCv("bilateral sigma_space must be positive"));
        }
        self.cv_filter_dispatch(
            src,
            1,
            border.code(),
            [sigma_color, sigma_space],
            border_value,
            None,
            radius,
        )
    }

    /// Median blur with a `kernel_size` square window;
    /// `kernel_size` is 3 or 5, as in kornia's `median_blur`.
    /// NaN taps order above every value.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCv`] for a kernel size other than 3 or
    /// 5, or a non-finite `border_value`; dispatch failure
    /// otherwise.
    pub fn cv_median_blur(
        &self,
        src: &GrayImage<'d>,
        kernel_size: u32,
        border: BorderMode,
        border_value: f32,
    ) -> Result<GrayImage<'d>> {
        if kernel_size != 3 && kernel_size != 5 {
            return Err(Error::InvalidCv("median kernel size must be 3 or 5"));
        }
        self.cv_filter_dispatch(
            src,
            2,
            border.code(),
            [0.0, 0.0],
            border_value,
            None,
            kernel_size,
        )
    }

    /// Morphological dilation: maximum over the structuring
    /// element. Radius 0 is the identity.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCv`] for a radius above 16 or a
    /// non-finite `border_value`; dispatch failure otherwise.
    pub fn cv_dilate(
        &self,
        src: &GrayImage<'d>,
        radius: u32,
        shape: MorphShape,
        border: BorderMode,
        border_value: f32,
    ) -> Result<GrayImage<'d>> {
        self.cv_morphology(src, radius, shape, false, border, border_value)
    }

    /// Morphological erosion: minimum over the structuring
    /// element. Radius 0 is the identity.
    ///
    /// # Errors
    ///
    /// As [`Self::cv_dilate`].
    pub fn cv_erode(
        &self,
        src: &GrayImage<'d>,
        radius: u32,
        shape: MorphShape,
        border: BorderMode,
        border_value: f32,
    ) -> Result<GrayImage<'d>> {
        self.cv_morphology(src, radius, shape, true, border, border_value)
    }

    /// Morphological opening: erosion then dilation with the
    /// same element, as in kornia's `open`.
    ///
    /// # Errors
    ///
    /// As [`Self::cv_dilate`].
    pub fn cv_morph_open(
        &self,
        src: &GrayImage<'d>,
        radius: u32,
        shape: MorphShape,
        border: BorderMode,
        border_value: f32,
    ) -> Result<GrayImage<'d>> {
        let eroded = self.cv_erode(src, radius, shape, border, border_value)?;
        self.cv_dilate(&eroded, radius, shape, border, border_value)
    }

    /// Morphological closing: dilation then erosion with the
    /// same element, as in kornia's `close`.
    ///
    /// # Errors
    ///
    /// As [`Self::cv_dilate`].
    pub fn cv_morph_close(
        &self,
        src: &GrayImage<'d>,
        radius: u32,
        shape: MorphShape,
        border: BorderMode,
        border_value: f32,
    ) -> Result<GrayImage<'d>> {
        let dilated = self.cv_dilate(src, radius, shape, border, border_value)?;
        self.cv_erode(&dilated, radius, shape, border, border_value)
    }

    fn cv_morphology(
        &self,
        src: &GrayImage<'d>,
        radius: u32,
        shape: MorphShape,
        erode: bool,
        border: BorderMode,
        border_value: f32,
    ) -> Result<GrayImage<'d>> {
        if radius > MAX_RADIUS {
            return Err(Error::InvalidCv("morphology radius must be in 0..=16"));
        }
        let packed = border.code() | (shape.code() << 16) | (u32::from(erode) << 24);
        self.cv_filter_dispatch(src, 3, packed, [0.0, 0.0], border_value, None, radius)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one dispatch carries mode, packed options, parameters, and taps"
    )]
    fn cv_filter_dispatch(
        &self,
        src: &GrayImage<'d>,
        mode: u32,
        packed: u32,
        params: [f32; 2],
        border_value: f32,
        taps: Option<&[f32]>,
        extent: u32,
    ) -> Result<GrayImage<'d>> {
        if !border_value.is_finite() {
            return Err(Error::InvalidCv("border value must be finite"));
        }
        let size = src.size();
        let dst = self.cv_create_gray(size)?;
        let tap_count = taps.map_or(1, <[f32]>::len);
        let taps_buf = crate::gpu::create_buffer(
            &self.device,
            Some("ephekta-cv-filter-taps"),
            u64::try_from(tap_count).unwrap_or(1) * 16,
            16,
            BufferUsage::COPY_SRC,
        )?;
        if let Some(taps) = taps {
            let mut raw = Vec::with_capacity(taps.len() * 16);
            for tap in taps {
                for value in [*tap, 0.0, 0.0, 0.0] {
                    raw.extend_from_slice(&value.to_le_bytes());
                }
            }
            self.queue.write_buffer_sync(&taps_buf, 0, &raw)?;
        }
        let dst_id = dst
            .texture
            .bindless_id(ResourceAccess::Write, 0)
            .ok_or(Error::MissingBindlessId("cv filter dst"))?;
        let src_id = src
            .texture
            .bindless_id(ResourceAccess::Read, 0)
            .ok_or(Error::MissingBindlessId("cv filter src"))?;
        let taps_id = taps_buf
            .bindless_id(ResourceAccess::Read)
            .ok_or(Error::MissingBindlessId("cv filter taps"))?;
        let pipeline = self.pipelines.get(PipelineKind::CvFilter)?;
        let mut encoder = crate::gpu::encoder(&self.device, Some("ephekta-cv-filter"));
        {
            let pass = crate::gpu::begin_compute(&mut encoder, Some("ephekta-cv-filter"));
            let mut pass = pass.set_pipeline(&pipeline);
            pass.set_bindings(
                &[dst_id, src_id, taps_id],
                ngpu::api::encoder::PushWords::new([
                    size[0],
                    size[1],
                    mode,
                    packed,
                    params[0].to_bits(),
                    params[1].to_bits(),
                    border_value.to_bits(),
                    extent,
                ]),
            );
            pass.declare_uses(&[
                ResourceUse::texture(&dst.texture, TextureUse::COMPUTE_STORAGE_WRITE),
                ResourceUse::texture(&src.texture, TextureUse::COMPUTE_SAMPLED_READ),
                ResourceUse::buffer(&taps_buf, BufferUse::COMPUTE_STORAGE_READ),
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
