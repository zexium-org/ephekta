//! Histogram counting, histogram equalization, and CLAHE
//! over gray images (slice 6).
//!
//! Kornia-imgproc works on u8 images; ephekta's gray values
//! are floats, so these kernels first quantize to 256 levels
//! (non-positive/NaN = 0, at or above 1 = 255, else
//! round-half-to-even(value * 255)) and return `level / 255`.
//! The binning, equalization LUT, CLAHE tile padding,
//! clipping/redistribution, and bilinear blend follow kornia's
//! `histogram` and `clahe` modules. Adapted from kornia-rs
//! (<https://github.com/kornia/kornia-rs>), licensed under
//! the Apache License, Version 2.0; see `NOTICE` in the
//! repository root.

use std::time::Duration;

use crate::gpu::Buffer;
use ngpu::api::encoder::{BufferUse, ResourceUse, TextureUse};
use ngpu::api::resource::{BufferUsage, ResourceAccess};

use super::GrayImage;
use super::reference::enhance::clahe_geometry;
use crate::{Ephekta, Error, PipelineKind, Result};

/// Most CLAHE tiles accepted (histogram + LUT buffers are
/// 1 KiB per tile each).
const MAX_TILES: u32 = 4096;

impl<'d> Ephekta<'d> {
    /// Histogram of a gray image into `num_bins` bins
    /// (1..=256): quantized level `l` lands in bin
    /// `(l * num_bins) / 256`, kornia's
    /// `compute_histogram` binning.
    ///
    /// Only the counts cross back to the CPU. This submits
    /// and waits: the counts are the result.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCv`] for `num_bins` outside 1..=256;
    /// missing bindless id, buffer creation, pipeline,
    /// submit, or readback failure otherwise.
    pub fn cv_histogram(&self, src: &GrayImage<'d>, num_bins: u32) -> Result<Vec<u32>> {
        if !(1..=256).contains(&num_bins) {
            return Err(Error::InvalidCv("histogram bins must be in 1..=256"));
        }
        let size = src.size();
        let hist = self.cv_create_u32_buffer("ephekta-cv-hist", num_bins)?;
        let lut = self.cv_create_u32_buffer("ephekta-cv-lut", 1)?;
        let dst = self.cv_create_gray([1, 1])?;
        let params = self.cv_hist_params([
            [size[0], size[1], size[0], size[1]],
            [1, 1, size[0], size[1]],
            [0, 0, 0, 0],
            [size[0].saturating_mul(size[1]), num_bins, 0, 0],
        ])?;
        let mut encoder = crate::gpu::encoder(&self.device, Some("ephekta-cv-histogram"));
        crate::gpu::clear_buffer(&mut encoder, &hist)?;
        self.cv_hist_pass(&mut encoder, &dst, src, &hist, &lut, &params, 0, size)?;
        let index = self.queue.submit([encoder.finish()?])?;
        self.queue.wait_timeout(index, Duration::from_secs(30))?;
        let mut raw = vec![0u8; num_bins as usize * 4];
        self.queue.read_buffer(&hist, 0, &mut raw)?;
        let (chunks, _) = raw.as_chunks::<4>();
        Ok(chunks.iter().map(|c| u32::from_le_bytes(*c)).collect())
    }

    /// Histogram equalization of a gray image, same size
    /// out. The LUT is kornia's `equalize_lut` (byte-exact
    /// with `cv2.equalizeHist` on the quantized levels,
    /// identity for a constant image). Fire and forget:
    /// later work on the queue is ordered after it.
    ///
    /// # Errors
    ///
    /// Missing bindless id, buffer/texture creation,
    /// pipeline, or submit failure.
    pub fn cv_equalize_hist(&self, src: &GrayImage<'d>) -> Result<GrayImage<'d>> {
        let size = src.size();
        let dst = self.cv_create_gray(size)?;
        let hist = self.cv_create_u32_buffer("ephekta-cv-hist", 256)?;
        let lut = self.cv_create_u32_buffer("ephekta-cv-lut", 256)?;
        let params = self.cv_hist_params([
            [size[0], size[1], size[0], size[1]],
            [1, 1, size[0], size[1]],
            [0, 0, 0, 0],
            [size[0].saturating_mul(size[1]), 256, 0, 0],
        ])?;
        let mut encoder = crate::gpu::encoder(&self.device, Some("ephekta-cv-equalize"));
        crate::gpu::clear_buffer(&mut encoder, &hist)?;
        self.cv_hist_pass(&mut encoder, &dst, src, &hist, &lut, &params, 0, size)?;
        self.cv_hist_pass(&mut encoder, &dst, src, &hist, &lut, &params, 1, [1, 1])?;
        self.cv_hist_pass(&mut encoder, &dst, src, &hist, &lut, &params, 2, size)?;
        let _ = self.queue.submit([encoder.finish()?])?;
        Ok(dst)
    }

    /// CLAHE (contrast-limited adaptive histogram
    /// equalization) of a gray image, same size out.
    /// `grid` is the tile grid `[tiles_x, tiles_y]`;
    /// `clip_limit <= 0` disables clipping (plain tiled
    /// AHE), as in kornia. Tile padding, clipping and
    /// redistribution, LUT scale, and the bilinear blend
    /// follow kornia's `clahe`. Fire and forget.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCv`] for a zero grid axis, more than
    /// 4096 tiles, or a non-finite `clip_limit`; dispatch
    /// failure otherwise.
    #[expect(
        clippy::cast_precision_loss,
        reason = "sizes and tile geometry are exact in f32 at the validated caps"
    )]
    pub fn cv_clahe(
        &self,
        src: &GrayImage<'d>,
        clip_limit: f64,
        grid: [u32; 2],
    ) -> Result<GrayImage<'d>> {
        if !clip_limit.is_finite() {
            return Err(Error::InvalidCv("CLAHE clip limit must be finite"));
        }
        if grid[0] == 0 || grid[1] == 0 || grid[0].saturating_mul(grid[1]) > MAX_TILES {
            return Err(Error::InvalidCv(
                "CLAHE grid must be non-zero with at most 4096 tiles",
            ));
        }
        let size = src.size();
        let g = clahe_geometry(size, grid, clip_limit)
            .ok_or(Error::InvalidCv("CLAHE geometry is degenerate"))?;
        let dst = self.cv_create_gray(size)?;
        let entries = g.tiles_x * g.tiles_y * 256;
        let hist = self.cv_create_u32_buffer("ephekta-cv-clahe-hist", entries)?;
        let lut = self.cv_create_u32_buffer("ephekta-cv-clahe-lut", entries)?;
        let params = self.cv_hist_params_f([
            [
                size[0] as f32,
                size[1] as f32,
                size[0] as f32,
                size[1] as f32,
            ],
            [
                g.tiles_x as f32,
                g.tiles_y as f32,
                g.tile_w as f32,
                g.tile_h as f32,
            ],
            [g.clip_limit as f32, g.lut_scale, 0.0, 0.0],
            [0.0, 256.0, 0.0, 0.0],
        ])?;
        let extended = [g.tiles_x * g.tile_w, g.tiles_y * g.tile_h];
        // Mode 3 reads the extended size from params row 0;
        // rewrite it for that pass via a second params buffer.
        let ext_params = self.cv_hist_params_f([
            [
                extended[0] as f32,
                extended[1] as f32,
                size[0] as f32,
                size[1] as f32,
            ],
            [
                g.tiles_x as f32,
                g.tiles_y as f32,
                g.tile_w as f32,
                g.tile_h as f32,
            ],
            [g.clip_limit as f32, g.lut_scale, 0.0, 0.0],
            [0.0, 256.0, 0.0, 0.0],
        ])?;
        let mut encoder = crate::gpu::encoder(&self.device, Some("ephekta-cv-clahe"));
        crate::gpu::clear_buffer(&mut encoder, &hist)?;
        self.cv_hist_pass(
            &mut encoder,
            &dst,
            src,
            &hist,
            &lut,
            &ext_params,
            3,
            extended,
        )?;
        self.cv_hist_pass(
            &mut encoder,
            &dst,
            src,
            &hist,
            &lut,
            &params,
            4,
            [g.tiles_x, g.tiles_y],
        )?;
        self.cv_hist_pass(&mut encoder, &dst, src, &hist, &lut, &params, 5, size)?;
        let _ = self.queue.submit([encoder.finish()?])?;
        Ok(dst)
    }

    pub(crate) fn cv_create_u32_buffer(&self, label: &str, count: u32) -> Result<Buffer<'d>> {
        crate::gpu::create_buffer(
            &self.device,
            Some(label),
            u64::from(count.max(1)) * 4,
            4,
            BufferUsage::COPY_SRC,
        )
    }

    fn cv_hist_params(&self, rows: [[u32; 4]; 4]) -> Result<Buffer<'d>> {
        #[expect(
            clippy::cast_precision_loss,
            reason = "sizes and counts are exact in f32 at the validated caps"
        )]
        let rows = rows.map(|row| row.map(|v| v as f32));
        self.cv_hist_params_f(rows)
    }

    fn cv_hist_params_f(&self, rows: [[f32; 4]; 4]) -> Result<Buffer<'d>> {
        let params = crate::gpu::create_buffer(
            &self.device,
            Some("ephekta-cv-hist-params"),
            64,
            16,
            BufferUsage::COPY_SRC,
        )?;
        let mut raw = Vec::with_capacity(64);
        for row in rows {
            for value in row {
                raw.extend_from_slice(&value.to_le_bytes());
            }
        }
        self.queue.write_buffer_sync(&params, 0, &raw)?;
        Ok(params)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one pass carries dst, src, hist, lut, params, mode, and dispatch size"
    )]
    fn cv_hist_pass(
        &self,
        encoder: &mut crate::gpu::CommandEncoder<'d>,
        dst: &GrayImage<'d>,
        src: &GrayImage<'d>,
        hist: &Buffer<'d>,
        lut: &Buffer<'d>,
        params: &Buffer<'d>,
        mode: u32,
        dispatch: [u32; 2],
    ) -> Result<()> {
        let dst_id = dst
            .texture
            .bindless_id(ResourceAccess::Write, 0)
            .ok_or(Error::MissingBindlessId("cv hist dst"))?;
        let src_id = src
            .texture
            .bindless_id(ResourceAccess::Read, 0)
            .ok_or(Error::MissingBindlessId("cv hist src"))?;
        // ReadWrite (UAV): the shader declares hist as
        // Scattered<Interlocked<uint>>; an SRV slot read as
        // UAV is the planes.slang bug of ephekta #38.
        let hist_id = hist
            .bindless_id(ResourceAccess::ReadWrite)
            .ok_or(Error::MissingBindlessId("cv hist"))?;
        let lut_id = lut
            .bindless_id(ResourceAccess::ReadWrite)
            .ok_or(Error::MissingBindlessId("cv lut"))?;
        let params_id = params
            .bindless_id(ResourceAccess::Read)
            .ok_or(Error::MissingBindlessId("cv hist params"))?;
        let pipeline = self.pipelines.get(PipelineKind::CvHist)?;
        let pass = crate::gpu::begin_compute(&mut *encoder, Some("ephekta-cv-hist"));
        let mut pass = pass.set_pipeline(&pipeline);
        pass.set_bindings(
            &[dst_id, src_id, hist_id, lut_id, params_id],
            ngpu::api::encoder::PushWords::new([mode]),
        );
        pass.declare_uses(&[
            ResourceUse::texture(&dst.texture, TextureUse::COMPUTE_STORAGE_WRITE),
            ResourceUse::texture(&src.texture, TextureUse::COMPUTE_SAMPLED_READ),
            ResourceUse::buffer(hist, BufferUse::COMPUTE_STORAGE_WRITE),
            ResourceUse::buffer(lut, BufferUse::COMPUTE_STORAGE_WRITE),
            ResourceUse::buffer(params, BufferUse::COMPUTE_STORAGE_READ),
        ]);
        pass.dispatch_workgroups(
            crate::gpu::workgroups(dispatch[0].div_ceil(16))?,
            crate::gpu::workgroups(dispatch[1].div_ceil(16))?,
            crate::gpu::workgroups(1)?,
        );
        Ok(())
    }
}
