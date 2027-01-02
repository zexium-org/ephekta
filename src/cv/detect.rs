//! Non-maximum suppression and top-k selection over a CV
//! response map (slice 2).
//!
//! The GPU pass appends every neighbourhood maximum above the
//! threshold to a point buffer through an atomic counter; the
//! CPU reads back only the counter and the appended points —
//! never the response image — then sorts by response and keeps
//! the strongest `max_points`. The suppression rule (threshold
//! plus neighbourhood maximum) follows the dilate-and-compare
//! of kornia-imgproc's good-features path, adapted from
//! kornia-rs (<https://github.com/kornia/kornia-rs>), licensed
//! under the Apache License, Version 2.0; see `NOTICE` in the
//! repository root.

use std::time::Duration;

use ngpu::api::encoder::{BufferUse, ResourceUse, TextureUse};
use ngpu::api::resource::{BufferUsage, ResourceAccess};

use super::{GrayImage, reference};
use crate::{Ephekta, Error, PipelineKind, Result};

/// One detected corner: pixel coordinates in the response map
/// (and therefore in the source gray image) plus its response.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct KeyPoint {
    pub x: u32,
    pub y: u32,
    pub response: f32,
}

/// What [`Ephekta::cv_detect_points`] keeps.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct DetectParams {
    /// A pixel must exceed this response to be kept.
    pub threshold: f32,
    /// Most points returned, strongest first.
    pub max_points: u32,
    /// Suppression neighbourhood half-size: a kept pixel is the
    /// maximum of its `(2 * radius + 1)^2` neighbourhood.
    /// `1` (the default) is the classic 3x3 maximum.
    pub radius: u32,
}

impl DetectParams {
    /// Parameters with the default 3x3 suppression neighbourhood
    /// (`radius == 1`).
    #[must_use]
    pub const fn new(threshold: f32, max_points: u32) -> Self {
        Self {
            threshold,
            max_points,
            radius: 1,
        }
    }

    /// Set the suppression neighbourhood half-size (1..=16).
    #[must_use]
    pub const fn with_radius(mut self, radius: u32) -> Self {
        self.radius = radius;
        self
    }
}

/// Candidate capacity floor: the point buffer holds at least
/// this many neighbourhood maxima before overflow is reported,
/// so a small `max_points` does not force a tiny buffer.
/// 262144 points is a 4 MiB buffer and a bounded readback.
const MIN_CANDIDATES: u32 = 1 << 18;

impl<'d> Ephekta<'d> {
    /// Detect points in a response map (from
    /// [`Self::cv_fast_response`] or [`Self::cv_harris_response`],
    /// or any gray image treated as a response): GPU
    /// non-maximum suppression, then CPU top-k selection.
    ///
    /// Only the point list crosses back to the CPU. Points are
    /// returned strongest first; response ties break by row,
    /// then column. Plateau maxima resolve to the lowest raster
    /// index, so a flat maximum yields one point.
    ///
    /// This submits and waits: detection is a synchronization
    /// point, unlike the fire-and-forget response kernels.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCv`] for a non-finite threshold or a
    /// radius outside 1..=16, and when the number of
    /// neighbourhood maxima exceeds the candidate capacity
    /// (`max(max_points, 262144)`, bounded by the pixel count):
    /// raise the threshold or the radius instead of receiving a
    /// silently partial set. Missing bindless id, buffer
    /// creation, pipeline, submit, or readback failure otherwise.
    #[expect(
        clippy::too_many_lines,
        reason = "one dispatch plus readback; splitting would scatter the flow"
    )]
    pub fn cv_detect_points(
        &self,
        response: &GrayImage<'d>,
        params: &DetectParams,
    ) -> Result<Vec<KeyPoint>> {
        if !params.threshold.is_finite() {
            return Err(Error::InvalidCv("detect threshold must be finite"));
        }
        if !(1..=16).contains(&params.radius) {
            return Err(Error::InvalidCv("detect radius must be in 1..=16"));
        }
        if params.max_points == 0 {
            return Ok(Vec::new());
        }
        let [w, h] = response.size();
        let capacity = params
            .max_points
            .max(MIN_CANDIDATES)
            .min(w.saturating_mul(h))
            .max(1);
        let points = crate::gpu::create_buffer(
            &self.device,
            Some("ephekta-cv-points"),
            u64::from(capacity) * 16,
            16,
            BufferUsage::COPY_SRC,
        )?;
        let counter = crate::gpu::create_buffer(
            &self.device,
            Some("ephekta-cv-counter"),
            4,
            4,
            BufferUsage::COPY_SRC,
        )?;
        let src_id = response
            .texture
            .bindless_id(ResourceAccess::Read, 0)
            .ok_or(Error::MissingBindlessId("cv response"))?;
        let points_id = points
            .bindless_id(ResourceAccess::Write)
            .ok_or(Error::MissingBindlessId("cv points"))?;
        let counter_id = counter
            .bindless_id(ResourceAccess::ReadWrite)
            .ok_or(Error::MissingBindlessId("cv counter"))?;
        let pipeline = self.pipelines.get(PipelineKind::CvNms)?;
        let mut encoder = crate::gpu::encoder(&self.device, Some("ephekta-cv-nms"));
        crate::gpu::clear_buffer(&mut encoder, &counter)?;
        {
            let pass = crate::gpu::begin_compute(&mut encoder, Some("ephekta-cv-nms"));
            let mut pass = pass.set_pipeline(&pipeline);
            pass.set_bindings(
                &[src_id, points_id, counter_id],
                ngpu::api::encoder::PushWords::new([
                    w,
                    h,
                    params.threshold.to_bits(),
                    params.radius,
                    capacity,
                ]),
            );
            pass.declare_uses(&[
                ResourceUse::texture(&response.texture, TextureUse::COMPUTE_SAMPLED_READ),
                ResourceUse::buffer(&points, BufferUse::COMPUTE_STORAGE_WRITE),
                ResourceUse::buffer(&counter, BufferUse::COMPUTE_STORAGE_WRITE),
            ]);
            pass.dispatch_workgroups(
                crate::gpu::workgroups(w.div_ceil(16))?,
                crate::gpu::workgroups(h.div_ceil(16))?,
                crate::gpu::workgroups(1)?,
            );
        }
        let index = self.queue.submit([encoder.finish()?])?;
        self.queue.wait_timeout(index, Duration::from_secs(30))?;
        let mut raw_count = [0u8; 4];
        self.queue.read_buffer(&counter, 0, &mut raw_count)?;
        let count = u32::from_le_bytes(raw_count);
        if count > capacity {
            return Err(Error::InvalidCv(
                "too many corner candidates; raise threshold or radius",
            ));
        }
        let mut raw = vec![0u8; count as usize * 16];
        if !raw.is_empty() {
            self.queue.read_buffer(&points, 0, &mut raw)?;
        }
        let (chunks, _) = raw.as_chunks::<16>();
        let mut detected: Vec<KeyPoint> = chunks
            .iter()
            .map(|chunk| {
                let (words, _) = chunk.as_chunks::<4>();
                let word = |i: usize| words.get(i).map_or(0.0, |bytes| f32::from_le_bytes(*bytes));
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "coordinates are exact non-negative integers in f32"
                )]
                KeyPoint {
                    x: word(0) as u32,
                    y: word(1) as u32,
                    response: word(2),
                }
            })
            .collect();
        reference::sort_points(&mut detected);
        detected.truncate(params.max_points as usize);
        Ok(detected)
    }
}
