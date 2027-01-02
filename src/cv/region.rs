//! Region kernels over gray images (slice 8): integral
//! image, exact Euclidean distance transform, and
//! connected-component labeling.
//!
//! The integral table is kornia-imgproc's inclusive
//! summed-area table built by its two-pass form; the
//! distance transform is its separable
//! Felzenszwalb-Huttenlocher parabolic-envelope transform
//! (foreground is value > 0, no foreground yields 1e10);
//! labeling is the Playne-Stephenson label-equivalence
//! fixpoint of kornia's CUDA CCL, renumbered on the CPU to
//! the same 1..N raster-order numbering as kornia's
//! min-index union-find and cv2's SAUF. Adapted from
//! kornia-rs (<https://github.com/kornia/kornia-rs>),
//! licensed under the Apache License, Version 2.0; see
//! `NOTICE` in the repository root.

use std::time::Duration;

use crate::gpu::Buffer;
use ngpu::api::encoder::{BufferUse, ResourceUse, TextureUse};
use ngpu::api::resource::ResourceAccess;

use super::GrayImage;
use crate::{Ephekta, Error, PipelineKind, Result};

/// Pixel connectivity for component labeling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Connectivity {
    /// Edge neighbours only (N, S, E, W).
    Four,
    /// Edge and corner neighbours.
    Eight,
}

/// Connected-component labels of a gray image.
///
/// 0 is background; components are numbered 1..=`count`
/// in raster order of each component's first pixel (the
/// numbering kornia and cv2's SAUF produce; kornia's
/// returned count additionally includes the background
/// label, this `count` does not).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ConnectedComponents {
    /// Row-major labels, `size[0] * size[1]` entries.
    pub labels: Vec<u32>,
    /// Number of foreground components.
    pub count: u32,
    /// Image size the labels belong to.
    pub size: [u32; 2],
}

impl<'d> Ephekta<'d> {
    /// Integral image (inclusive summed-area table) of a
    /// gray image, same size out: the value at `(x, y)` is
    /// the sum of all pixels above and to the left,
    /// inclusive, with no leading zero row or column —
    /// kornia-imgproc's `integral_image_f32` table. A box
    /// sum over `x0..=x1, y0..=y1` is
    /// `I(x1, y1) - I(x0 - 1, y1) - I(x1, y0 - 1) +
    /// I(x0 - 1, y0 - 1)`, dropping terms whose index is
    /// negative. Fire-and-forget, like the response
    /// kernels.
    ///
    /// # Errors
    ///
    /// Missing bindless id, texture creation, pipeline, or
    /// submit failure.
    pub fn cv_integral_image(&self, src: &GrayImage<'d>) -> Result<GrayImage<'d>> {
        let size = src.size();
        let tmp = self.cv_create_gray(size)?;
        let dst = self.cv_create_gray(size)?;
        let buf0 = self.cv_create_u32_buffer("ephekta-cv-region", 1)?;
        let buf1 = self.cv_create_u32_buffer("ephekta-cv-region", 1)?;
        let changed = self.cv_create_u32_buffer("ephekta-cv-region-changed", 1)?;
        let mut encoder = crate::gpu::encoder(&self.device, Some("ephekta-cv-integral"));
        self.cv_region_pass(&mut encoder, &tmp, src, &buf0, &buf1, &changed, size, 0, 0)?;
        self.cv_region_pass(&mut encoder, &dst, &tmp, &buf0, &buf1, &changed, size, 1, 0)?;
        let _ = self.queue.submit([encoder.finish()?])?;
        Ok(dst)
    }

    /// Euclidean distance transform of a binary gray
    /// image, same size out: each pixel holds the distance
    /// to the nearest foreground pixel (value > 0), so
    /// foreground pixels are 0. An image with no
    /// foreground yields 1e10 everywhere. This is
    /// kornia-imgproc's exact separable transform, not a
    /// chamfer approximation; the 1D passes run in f32
    /// where kornia uses f64, so squared distances above
    /// 2^24 lose integer precision in the intermediate.
    /// Fire-and-forget.
    ///
    /// # Errors
    ///
    /// Missing bindless id, buffer/texture creation,
    /// pipeline, or submit failure.
    pub fn cv_distance_transform(&self, src: &GrayImage<'d>) -> Result<GrayImage<'d>> {
        let size = src.size();
        let pixels = size[0].saturating_mul(size[1]);
        let tmp = self.cv_create_gray(size)?;
        let dst = self.cv_create_gray(size)?;
        // Envelope scratch: indices (one slice per row or
        // column, `pixels` total either way) and boundaries
        // (one extra entry per slice).
        let buf0 = self.cv_create_u32_buffer("ephekta-cv-edt-v", pixels)?;
        let z_count = size[1]
            .saturating_mul(size[0].saturating_add(1))
            .max(size[0].saturating_mul(size[1].saturating_add(1)));
        let buf1 = self.cv_create_u32_buffer("ephekta-cv-edt-z", z_count)?;
        let changed = self.cv_create_u32_buffer("ephekta-cv-region-changed", 1)?;
        let mut encoder = crate::gpu::encoder(&self.device, Some("ephekta-cv-distance-transform"));
        self.cv_region_pass(&mut encoder, &tmp, src, &buf0, &buf1, &changed, size, 2, 0)?;
        self.cv_region_pass(&mut encoder, &dst, &tmp, &buf0, &buf1, &changed, size, 3, 0)?;
        let _ = self.queue.submit([encoder.finish()?])?;
        Ok(dst)
    }

    /// Label the connected components of the nonzero
    /// pixels of a gray image (NaN is background).
    ///
    /// Only the label list crosses back to the CPU. This
    /// submits and waits per relaxation sweep batch, like
    /// Canny hysteresis: sweeps repeat until one decreases
    /// no label, which proves the label-equivalence
    /// fixpoint.
    ///
    /// # Errors
    ///
    /// Missing bindless id, buffer creation, pipeline,
    /// submit, or readback failure; [`Error::InvalidCv`]
    /// if the relaxation does not converge.
    pub fn cv_connected_components(
        &self,
        src: &GrayImage<'d>,
        connectivity: Connectivity,
    ) -> Result<ConnectedComponents> {
        let size = src.size();
        let pixels = size[0].saturating_mul(size[1]);
        let dst = self.cv_create_gray([1, 1])?;
        let labels = self.cv_create_u32_buffer("ephekta-cv-ccl-labels", pixels)?;
        let buf1 = self.cv_create_u32_buffer("ephekta-cv-region", 1)?;
        let changed = self.cv_create_u32_buffer("ephekta-cv-ccl-changed", 1)?;
        let aux = match connectivity {
            Connectivity::Four => 4,
            Connectivity::Eight => 8,
        };

        let mut encoder =
            crate::gpu::encoder(&self.device, Some("ephekta-cv-connected-components"));
        self.cv_region_pass(
            &mut encoder,
            &dst,
            src,
            &labels,
            &buf1,
            &changed,
            size,
            4,
            aux,
        )?;
        crate::gpu::clear_buffer(&mut encoder, &changed)?;
        self.cv_region_pass(
            &mut encoder,
            &dst,
            src,
            &labels,
            &buf1,
            &changed,
            size,
            5,
            aux,
        )?;
        let index = self.queue.submit([encoder.finish()?])?;
        self.queue.wait_timeout(index, Duration::from_secs(30))?;

        // Relaunch until a sweep decreases nothing. Every
        // decreasing sweep moves at least one label closer
        // to its component minimum, so `pixels` bounds the
        // rounds (in practice the longest component path
        // divided by the 32 in-sweep relaxations).
        let mut rounds = 0u32;
        loop {
            let mut raw = [0u8; 4];
            self.queue.read_buffer(&changed, 0, &mut raw)?;
            if u32::from_le_bytes(raw) == 0 {
                break;
            }
            rounds += 1;
            if rounds > pixels {
                return Err(Error::InvalidCv(
                    "connected-component labeling did not converge",
                ));
            }
            let mut encoder = crate::gpu::encoder(&self.device, Some("ephekta-cv-ccl-relax"));
            crate::gpu::clear_buffer(&mut encoder, &changed)?;
            self.cv_region_pass(
                &mut encoder,
                &dst,
                src,
                &labels,
                &buf1,
                &changed,
                size,
                5,
                aux,
            )?;
            let index = self.queue.submit([encoder.finish()?])?;
            self.queue.wait_timeout(index, Duration::from_secs(30))?;
        }

        let mut raw = vec![0u8; pixels as usize * 4];
        self.queue.read_buffer(&labels, 0, &mut raw)?;
        let (words, _) = raw.as_chunks::<4>();
        let canonical: Vec<u32> = words.iter().map(|w| u32::from_le_bytes(*w)).collect();
        Ok(renumber(&canonical, size))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one pass carries dst, src, three buffers, size, mode, and aux"
    )]
    fn cv_region_pass(
        &self,
        encoder: &mut crate::gpu::CommandEncoder<'d>,
        dst: &GrayImage<'d>,
        src: &GrayImage<'d>,
        buf0: &Buffer<'d>,
        buf1: &Buffer<'d>,
        changed: &Buffer<'d>,
        size: [u32; 2],
        mode: u32,
        aux: u32,
    ) -> Result<()> {
        let dst_id = dst
            .texture
            .bindless_id(ResourceAccess::Write, 0)
            .ok_or(Error::MissingBindlessId("cv region dst"))?;
        let src_id = src
            .texture
            .bindless_id(ResourceAccess::Read, 0)
            .ok_or(Error::MissingBindlessId("cv region src"))?;
        // ReadWrite (UAV): the shader declares buf0/changed
        // as Scattered<Interlocked<uint>>; an SRV slot read
        // as UAV is the planes.slang bug of ephekta #38.
        let buf0_id = buf0
            .bindless_id(ResourceAccess::ReadWrite)
            .ok_or(Error::MissingBindlessId("cv region buf0"))?;
        let buf1_id = buf1
            .bindless_id(ResourceAccess::ReadWrite)
            .ok_or(Error::MissingBindlessId("cv region buf1"))?;
        let changed_id = changed
            .bindless_id(ResourceAccess::ReadWrite)
            .ok_or(Error::MissingBindlessId("cv region changed"))?;
        let pipeline = self.pipelines.get(PipelineKind::CvRegion)?;
        // Row modes dispatch one thread per row, column
        // modes one per column; the rest one per pixel.
        let dispatch = match mode {
            0 | 2 => [1, size[1].div_ceil(16)],
            1 | 3 => [size[0].div_ceil(16), 1],
            _ => [size[0].div_ceil(16), size[1].div_ceil(16)],
        };
        let pass = crate::gpu::begin_compute(&mut *encoder, Some("ephekta-cv-region"));
        let mut pass = pass.set_pipeline(&pipeline);
        pass.set_bindings(
            &[dst_id, src_id, buf0_id, buf1_id, changed_id],
            ngpu::api::encoder::PushWords::new([size[0], size[1], mode, aux]),
        );
        pass.declare_uses(&[
            ResourceUse::texture(&dst.texture, TextureUse::COMPUTE_STORAGE_WRITE),
            ResourceUse::texture(&src.texture, TextureUse::COMPUTE_SAMPLED_READ),
            ResourceUse::buffer(buf0, BufferUse::COMPUTE_STORAGE_WRITE),
            ResourceUse::buffer(buf1, BufferUse::COMPUTE_STORAGE_WRITE),
            ResourceUse::buffer(changed, BufferUse::COMPUTE_STORAGE_WRITE),
        ]);
        pass.dispatch_workgroups(
            crate::gpu::workgroups(dispatch[0])?,
            crate::gpu::workgroups(dispatch[1])?,
            crate::gpu::workgroups(1)?,
        );
        Ok(())
    }
}

/// Renumber canonical labels (component minimum index + 1,
/// 0 = background) to 1..N in raster order of first
/// appearance.
fn renumber(canonical: &[u32], size: [u32; 2]) -> ConnectedComponents {
    let mut map = vec![0u32; canonical.len() + 1];
    let mut count = 0u32;
    let labels = canonical
        .iter()
        .map(|&label| {
            if label == 0 {
                return 0;
            }
            let Some(slot) = map.get_mut(label as usize) else {
                return 0;
            };
            if *slot == 0 {
                count += 1;
                *slot = count;
            }
            *slot
        })
        .collect();
    ConnectedComponents {
        labels,
        count,
        size,
    }
}
