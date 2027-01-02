//! Geometric transforms over gray images (slice 4): affine and
//! perspective warp plus generic remap.
//!
//! The forward matrix is inverted on the CPU and each
//! destination pixel samples the source at the inverse-mapped
//! coordinate, as in kornia-imgproc's `warp_affine` and
//! `warp_perspective`; remap takes the source coordinate per
//! destination pixel from two map images, as in
//! kornia-imgproc's `remap`. Adapted from kornia-rs
//! (<https://github.com/kornia/kornia-rs>), licensed under the
//! Apache License, Version 2.0; see `NOTICE` in the repository
//! root.

use ngpu::api::encoder::{BufferUse, ResourceUse, TextureUse};
use ngpu::api::resource::{BufferUsage, ResourceAccess, TextureFlags, TextureFormat, TextureKind};

use super::GrayImage;
use crate::{Ephekta, Error, PipelineKind, Result};

/// How a fractional source coordinate is sampled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Interpolation {
    /// Nearest pixel, rounding half away from zero.
    Nearest,
    /// Bilinear blend of the four neighbouring pixels.
    Bilinear,
}

impl Interpolation {
    pub(crate) const fn code(self) -> u32 {
        match self {
            Self::Nearest => 0,
            Self::Bilinear => 1,
        }
    }
}

/// What a tap outside the source image reads.
///
/// Kornia's warp and remap fix this to constant zero; ephekta
/// makes the mode and value the caller's choice, shared with
/// the spatial filters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BorderMode {
    /// The caller-supplied border value. For warp/remap a
    /// source coordinate outside `[0, width) x [0, height)`
    /// (or NaN) yields the value outright; for filters each
    /// out-of-image tap reads it.
    Constant,
    /// The nearest edge pixel, repeated.
    Replicate,
    /// Reflect about the edge without repeating it
    /// (`-1 -> 1`, `width -> width - 2`).
    Reflect101,
}

impl BorderMode {
    pub(crate) const fn code(self) -> u32 {
        match self {
            Self::Constant => 0,
            Self::Replicate => 1,
            Self::Reflect101 => 2,
        }
    }
}

/// Invert a forward 2x3 affine matrix, kornia-imgproc style:
/// `None` when the determinant is zero or the inverse is not
/// finite.
pub(super) fn invert_affine(m: &[f32; 6]) -> Option<[f32; 6]> {
    let determinant = m[0].mul_add(m[4], -(m[1] * m[3]));
    if determinant == 0.0 || !determinant.is_finite() {
        return None;
    }
    let inv_det = 1.0 / determinant;
    let inv = [
        m[4] * inv_det,
        -m[1] * inv_det,
        0.0,
        -m[3] * inv_det,
        m[0] * inv_det,
        0.0,
    ];
    let inv = [
        inv[0],
        inv[1],
        -(inv[0].mul_add(m[2], inv[1] * m[5])),
        inv[3],
        inv[4],
        -(inv[3].mul_add(m[2], inv[4] * m[5])),
    ];
    inv.iter().all(|v| v.is_finite()).then_some(inv)
}

/// Invert a forward 3x3 homography, kornia-imgproc style:
/// `None` when singular, near-singular relative to the
/// homogeneous scale, or non-finite.
pub(super) fn invert_perspective(m: &[f32; 9]) -> Option<[f32; 9]> {
    let det = m[0].mul_add(
        m[4].mul_add(m[8], -(m[5] * m[7])),
        -m[1].mul_add(
            m[3].mul_add(m[8], -(m[5] * m[6])),
            -(m[2] * m[3].mul_add(m[7], -(m[4] * m[6]))),
        ),
    );
    if !det.is_finite() || det == 0.0 {
        return None;
    }
    let scale = if m[8] == 0.0 {
        m[6].abs().max(m[7].abs()).min(1.0)
    } else {
        m[8].abs()
    };
    if (det / (scale * scale * scale)).abs() < 1e-10 {
        return None;
    }
    let adj = [
        m[4].mul_add(m[8], -(m[5] * m[7])),
        m[2].mul_add(m[7], -(m[1] * m[8])),
        m[1].mul_add(m[5], -(m[2] * m[4])),
        m[5].mul_add(m[6], -(m[3] * m[8])),
        m[0].mul_add(m[8], -(m[2] * m[6])),
        m[2].mul_add(m[3], -(m[0] * m[5])),
        m[3].mul_add(m[7], -(m[4] * m[6])),
        m[1].mul_add(m[6], -(m[0] * m[7])),
        m[0].mul_add(m[4], -(m[1] * m[3])),
    ];
    let inv_det = 1.0 / det;
    let inv = adj.map(|v| v * inv_det);
    inv.iter().all(|v| v.is_finite()).then_some(inv)
}

impl<'d> Ephekta<'d> {
    /// Affine warp of a gray image: `matrix` is the forward
    /// 2x3 transform (row-major `[a, b, tx, c, d, ty]`, source
    /// to destination); the destination is `dst_size`. Pixel
    /// centers sit at integer coordinates.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCv`] when the matrix is singular or
    /// non-finite, or `border_value` is non-finite;
    /// [`Error::InvalidSize`] for a zero destination axis;
    /// dispatch failure otherwise.
    pub fn cv_warp_affine(
        &self,
        src: &GrayImage<'d>,
        dst_size: [u32; 2],
        matrix: [f32; 6],
        interpolation: Interpolation,
        border: BorderMode,
        border_value: f32,
    ) -> Result<GrayImage<'d>> {
        let inverse =
            invert_affine(&matrix).ok_or(Error::InvalidCv("affine matrix is singular"))?;
        let rows = [
            [inverse[0], inverse[1], inverse[2], 0.0],
            [inverse[3], inverse[4], inverse[5], 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        self.cv_warp_dispatch(
            src,
            dst_size,
            None,
            &rows,
            0,
            interpolation,
            border,
            border_value,
        )
    }

    /// Perspective warp of a gray image: `matrix` is the
    /// forward 3x3 homography (row-major, source to
    /// destination); the destination is `dst_size`.
    ///
    /// # Errors
    ///
    /// As [`Self::cv_warp_affine`], with near-singular
    /// homographies also rejected.
    pub fn cv_warp_perspective(
        &self,
        src: &GrayImage<'d>,
        dst_size: [u32; 2],
        matrix: [f32; 9],
        interpolation: Interpolation,
        border: BorderMode,
        border_value: f32,
    ) -> Result<GrayImage<'d>> {
        let inverse = invert_perspective(&matrix)
            .ok_or(Error::InvalidCv("perspective matrix is singular"))?;
        let rows = [
            [inverse[0], inverse[1], inverse[2], 0.0],
            [inverse[3], inverse[4], inverse[5], 0.0],
            [inverse[6], inverse[7], inverse[8], 0.0],
        ];
        self.cv_warp_dispatch(
            src,
            dst_size,
            None,
            &rows,
            1,
            interpolation,
            border,
            border_value,
        )
    }

    /// Generic remap: destination pixel `(x, y)` samples `src`
    /// at `(map_x(x, y), map_y(x, y))`. The destination size is
    /// the map size; both maps must agree.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCv`] when the maps differ in size or
    /// `border_value` is non-finite; dispatch failure
    /// otherwise.
    pub fn cv_remap(
        &self,
        src: &GrayImage<'d>,
        map_x: &GrayImage<'d>,
        map_y: &GrayImage<'d>,
        interpolation: Interpolation,
        border: BorderMode,
        border_value: f32,
    ) -> Result<GrayImage<'d>> {
        if map_x.size() != map_y.size() {
            return Err(Error::InvalidCv("remap maps must have the same size"));
        }
        self.cv_warp_dispatch(
            src,
            map_x.size(),
            Some((map_x, map_y)),
            &[[0.0; 4]; 3],
            2,
            interpolation,
            border,
            border_value,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one dispatch carries source, maps, matrix rows, and sampling options"
    )]
    fn cv_warp_dispatch(
        &self,
        src: &GrayImage<'d>,
        dst_size: [u32; 2],
        maps: Option<(&GrayImage<'d>, &GrayImage<'d>)>,
        rows: &[[f32; 4]; 3],
        mode: u32,
        interpolation: Interpolation,
        border: BorderMode,
        border_value: f32,
    ) -> Result<GrayImage<'d>> {
        if dst_size[0] == 0 || dst_size[1] == 0 {
            return Err(Error::InvalidSize(dst_size));
        }
        if !border_value.is_finite() {
            return Err(Error::InvalidCv("border value must be finite"));
        }
        let dst = self.cv_create_gray(dst_size)?;
        let params = crate::gpu::create_buffer(
            &self.device,
            Some("ephekta-cv-warp-params"),
            48,
            16,
            BufferUsage::COPY_SRC,
        )?;
        let mut raw = Vec::with_capacity(48);
        for row in rows {
            for value in row {
                raw.extend_from_slice(&value.to_le_bytes());
            }
        }
        self.queue.write_buffer_sync(&params, 0, &raw)?;
        let (u_map, v_map) = maps.unwrap_or((src, src));
        let dst_id = dst
            .texture
            .bindless_id(ResourceAccess::Write, 0)
            .ok_or(Error::MissingBindlessId("cv warp dst"))?;
        let src_id = src
            .texture
            .bindless_id(ResourceAccess::Read, 0)
            .ok_or(Error::MissingBindlessId("cv warp src"))?;
        let u_id = u_map
            .texture
            .bindless_id(ResourceAccess::Read, 0)
            .ok_or(Error::MissingBindlessId("cv remap map_x"))?;
        let v_id = v_map
            .texture
            .bindless_id(ResourceAccess::Read, 0)
            .ok_or(Error::MissingBindlessId("cv remap map_y"))?;
        let params_id = params
            .bindless_id(ResourceAccess::Read)
            .ok_or(Error::MissingBindlessId("cv warp params"))?;
        let pipeline = self.pipelines.get(PipelineKind::CvWarp)?;
        let [src_w, src_h] = src.size();
        let mut encoder = crate::gpu::encoder(&self.device, Some("ephekta-cv-warp"));
        {
            let pass = crate::gpu::begin_compute(&mut encoder, Some("ephekta-cv-warp"));
            let mut pass = pass.set_pipeline(&pipeline);
            pass.set_bindings(
                &[dst_id, src_id, u_id, v_id, params_id],
                ngpu::api::encoder::PushWords::new([
                    dst_size[0],
                    dst_size[1],
                    src_w,
                    src_h,
                    mode,
                    interpolation.code() | (border.code() << 8),
                    border_value.to_bits(),
                ]),
            );
            pass.declare_uses(&[
                ResourceUse::texture(&dst.texture, TextureUse::COMPUTE_STORAGE_WRITE),
                ResourceUse::texture(&src.texture, TextureUse::COMPUTE_SAMPLED_READ),
                ResourceUse::texture(&u_map.texture, TextureUse::COMPUTE_SAMPLED_READ),
                ResourceUse::texture(&v_map.texture, TextureUse::COMPUTE_SAMPLED_READ),
                ResourceUse::buffer(&params, BufferUse::COMPUTE_STORAGE_READ),
            ]);
            pass.dispatch_workgroups(
                crate::gpu::workgroups(dst_size[0].div_ceil(16))?,
                crate::gpu::workgroups(dst_size[1].div_ceil(16))?,
                crate::gpu::workgroups(1)?,
            );
        }
        let _ = self.queue.submit([encoder.finish()?])?;
        Ok(dst)
    }

    /// Allocate an uninitialized gray image of `size`.
    pub(crate) fn cv_create_gray(&self, size: [u32; 2]) -> Result<GrayImage<'d>> {
        let texture = crate::gpu::create_texture(
            &self.device,
            Some("ephekta-cv-gray"),
            [size[0], size[1]],
            TextureFormat::R32Float,
            TextureKind::DirectInterpolated,
            TextureFlags::COPY_SRC,
            1,
        )?;
        Ok(GrayImage { texture })
    }
}
