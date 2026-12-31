//! Pyramidal Lucas-Kanade point tracking (slice 3).
//!
//! One GPU thread per point, one pyramid level per dispatch,
//! coarsest first: forward-additive Gauss-Newton on the previous
//! image's normalized Scharr gradients, structure tensor summed
//! over the `(2 * radius + 1)^2` window, bilinear sampling with
//! clamped edges. Only the point list crosses back to the CPU —
//! never an image — so the zero-copy property of the compositing
//! pipeline is preserved.
//!
//! The algorithm follows kornia-imgproc's `optical_flow_pyr_lk`
//! (21x21 window, minimum-eigenvalue rejection normalized by the
//! window pixel count, epsilon termination), adapted from
//! kornia-rs (<https://github.com/kornia/kornia-rs>), licensed
//! under the Apache License, Version 2.0; see `NOTICE` in the
//! repository root.

use std::time::Duration;

use ngpu::api::{Access, BufferDesc, BufferFlags, BufferKind, ResourceAccess, ResourceUse};

use super::GrayImage;
use crate::{Ephekta, Error, PipelineKind, Result};

/// What [`Ephekta::cv_track_points`] runs. The defaults match
/// kornia-imgproc's `PyrLKParams`: 21x21 window, 3 pyramid
/// levels above the base, 30 iterations, epsilon 0.01, minimum
/// eigenvalue 1e-4.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct TrackParams {
    /// Integration window half-size: the window is
    /// `(2 * radius + 1)^2` pixels. At most 10 (the 21x21
    /// window kornia supports).
    pub radius: u32,
    /// Coarsest pyramid level used; 0 is single-scale tracking.
    /// Levels no larger than the window in either axis are not
    /// tracked on, so small images may use fewer levels (the
    /// base level always runs).
    pub max_level: u32,
    /// Maximum Gauss-Newton iterations per pyramid level.
    pub max_iterations: u32,
    /// Iterations stop when the update length falls below this,
    /// in level pixels.
    pub epsilon: f32,
    /// A track is lost when the structure tensor's minimum
    /// eigenvalue, normalized by the window pixel count, falls
    /// below this (flat or straight-edge patches). The units
    /// are squared intensity per pixel squared, so the right
    /// value scales with the image encoding: the 1e-4 default
    /// matches kornia, and low-contrast `[0, 1]` images may
    /// want a smaller threshold.
    pub min_eigen_threshold: f32,
}

impl Default for TrackParams {
    fn default() -> Self {
        Self {
            radius: 10,
            max_level: 3,
            max_iterations: 30,
            epsilon: 0.01,
            min_eigen_threshold: 1e-4,
        }
    }
}

impl TrackParams {
    /// Parameters with the kornia defaults (see the struct docs).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the window half-size (1..=10).
    #[must_use]
    pub const fn with_radius(mut self, radius: u32) -> Self {
        self.radius = radius;
        self
    }

    /// Set the coarsest pyramid level (0..=8).
    #[must_use]
    pub const fn with_max_level(mut self, max_level: u32) -> Self {
        self.max_level = max_level;
        self
    }

    /// Set the per-level iteration cap (at least 1).
    #[must_use]
    pub const fn with_max_iterations(mut self, max_iterations: u32) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Set the convergence epsilon, in level pixels.
    #[must_use]
    pub const fn with_epsilon(mut self, epsilon: f32) -> Self {
        self.epsilon = epsilon;
        self
    }

    /// Set the minimum-eigenvalue threshold.
    #[must_use]
    pub const fn with_min_eigen_threshold(mut self, min_eigen_threshold: f32) -> Self {
        self.min_eigen_threshold = min_eigen_threshold;
        self
    }

    fn validate(&self) -> Result<()> {
        if !(1..=10).contains(&self.radius) {
            return Err(Error::InvalidCv("track radius must be in 1..=10"));
        }
        if self.max_level > 8 {
            return Err(Error::InvalidCv("track max_level must be in 0..=8"));
        }
        if self.max_iterations == 0 {
            return Err(Error::InvalidCv("track max_iterations must be positive"));
        }
        if !self.epsilon.is_finite() || self.epsilon < 0.0 {
            return Err(Error::InvalidCv(
                "track epsilon must be finite and non-negative",
            ));
        }
        if !self.min_eigen_threshold.is_finite() || self.min_eigen_threshold < 0.0 {
            return Err(Error::InvalidCv(
                "track min_eigen_threshold must be finite and non-negative",
            ));
        }
        Ok(())
    }
}

/// One tracked point, in base-level pixel coordinates (pixel
/// centers at integer coordinates).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct TrackedPoint {
    /// Position in the next image. For a lost track this is the
    /// last guess, scaled to base-level coordinates.
    pub position: [f32; 2],
    /// Whether the track survived every level: the patch had
    /// enough structure (minimum eigenvalue) and the point
    /// stayed inside the image.
    pub status: bool,
    /// Mean absolute patch difference at the final position on
    /// the base level; 0 for a lost track.
    pub error: f32,
}

/// Pyramid levels actually tracked: `max_level + 1` capped by
/// the pyramid the image supports, dropping coarse levels no
/// larger than the window in either axis (kornia's rule), but
/// always keeping the base level. Shared with the CPU reference
/// so both walk the same levels.
pub const fn usable_levels(size: [u32; 2], params: &TrackParams) -> u32 {
    let window = 2 * params.radius + 1;
    let mut levels = 1;
    let mut level_size = size;
    while levels <= params.max_level {
        let next = [level_size[0].div_ceil(2), level_size[1].div_ceil(2)];
        if next[0] <= window || next[1] <= window {
            break;
        }
        level_size = next;
        levels += 1;
    }
    levels
}

impl Ephekta {
    /// Track points from `prev` to `next` with pyramidal
    /// Lucas-Kanade. `points` are base-level pixel coordinates
    /// in `prev` (subpixel allowed, pixel centers at integer
    /// coordinates); the result has one [`TrackedPoint`] per
    /// input point, in order. Both images must have the same
    /// size.
    ///
    /// The pyramids are built on the GPU and only the point
    /// list is read back. This submits and waits: tracking is a
    /// synchronization point, like
    /// [`Self::cv_detect_points`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCv`] for parameters outside their
    /// documented ranges or mismatched image sizes; missing
    /// bindless id, buffer creation, pipeline, submit, or
    /// readback failure otherwise.
    pub fn cv_track_points(
        &self,
        prev: &GrayImage,
        next: &GrayImage,
        points: &[[f32; 2]],
        params: &TrackParams,
    ) -> Result<Vec<TrackedPoint>> {
        params.validate()?;
        if prev.size() != next.size() {
            return Err(Error::InvalidCv("track images must have the same size"));
        }
        if points.is_empty() {
            return Ok(Vec::new());
        }
        let levels = usable_levels(prev.size(), params);
        let prev_pyr = self.cv_gaussian_pyramid(prev, levels)?;
        let next_pyr = self.cv_gaussian_pyramid(next, levels)?;
        let count = u32::try_from(points.len()).unwrap_or(u32::MAX);

        let points_buf = self.device.create_buffer(&BufferDesc {
            label: Some("ephekta-cv-track-points"),
            size: u64::from(count) * 16,
            kind: BufferKind::Scattered,
            element_stride: Some(16),
            flags: BufferFlags::COPY_SRC,
        })?;
        let state_buf = self.device.create_buffer(&BufferDesc {
            label: Some("ephekta-cv-track-state"),
            size: u64::from(count) * 16,
            kind: BufferKind::Scattered,
            element_stride: Some(16),
            flags: BufferFlags::COPY_SRC,
        })?;
        // Initial guess: the point itself, in coarsest-level
        // coordinates; status alive, error unset.
        #[expect(
            clippy::cast_precision_loss,
            reason = "pyramid level count is at most 9"
        )]
        let coarse_scale = 1.0 / (1u32 << (levels - 1)) as f32;
        let mut raw_points = Vec::with_capacity(points.len() * 16);
        let mut raw_state = Vec::with_capacity(points.len() * 16);
        for point in points {
            for value in [point[0], point[1], 0.0, 0.0] {
                raw_points.extend_from_slice(&value.to_le_bytes());
            }
            for value in [point[0] * coarse_scale, point[1] * coarse_scale, 1.0, 0.0] {
                raw_state.extend_from_slice(&value.to_le_bytes());
            }
        }
        self.queue.write_buffer(&points_buf, 0, &raw_points)?;
        self.queue.write_buffer(&state_buf, 0, &raw_state)?;

        let points_id = points_buf
            .bindless_id(ResourceAccess::Read)
            .ok_or(Error::MissingBindlessId("cv track points"))?;
        let state_id = state_buf
            .bindless_id(ResourceAccess::ReadWrite)
            .ok_or(Error::MissingBindlessId("cv track state"))?;
        let mut encoder = self.device.create_command_encoder(Some("ephekta-cv-lk"));
        self.record_track_levels(
            &mut encoder,
            &prev_pyr,
            &next_pyr,
            &points_buf,
            &state_buf,
            points_id,
            state_id,
            count,
            params,
        )?;
        let index = self.queue.submit([encoder.finish()?])?;
        self.queue.wait_timeout(index, Duration::from_secs(30))?;
        let mut raw = vec![0u8; points.len() * 16];
        self.queue.read_buffer(&state_buf, 0, &mut raw)?;
        let (chunks, _) = raw.as_chunks::<16>();
        Ok(chunks
            .iter()
            .map(|chunk| {
                let (words, _) = chunk.as_chunks::<4>();
                let word = |i: usize| words.get(i).map_or(0.0, |bytes| f32::from_le_bytes(*bytes));
                TrackedPoint {
                    position: [word(0), word(1)],
                    status: word(2) > 0.5,
                    error: word(3),
                }
            })
            .collect())
    }

    /// Record one dispatch per pyramid level, coarsest first,
    /// into `encoder`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one dispatch per level needs both pyramids, both buffers, and the parameters"
    )]
    fn record_track_levels(
        &self,
        encoder: &mut ngpu::api::CommandEncoder,
        prev_pyr: &[GrayImage],
        next_pyr: &[GrayImage],
        points_buf: &ngpu::api::Buffer,
        state_buf: &ngpu::api::Buffer,
        points_id: ngpu::api::BindlessId,
        state_id: ngpu::api::BindlessId,
        count: u32,
        params: &TrackParams,
    ) -> Result<()> {
        let pipeline = self.pipelines.get(PipelineKind::CvLk)?;
        let levels = u32::try_from(prev_pyr.len()).unwrap_or(u32::MAX);
        for level in (0..levels).rev() {
            let prev_level = prev_pyr
                .get(level as usize)
                .ok_or(Error::InvalidCv("track pyramid level missing"))?;
            let next_level = next_pyr
                .get(level as usize)
                .ok_or(Error::InvalidCv("track pyramid level missing"))?;
            let [w, h] = prev_level.size();
            let prev_id = prev_level
                .texture
                .bindless_id(ResourceAccess::Read, 0)
                .ok_or(Error::MissingBindlessId("cv track prev"))?;
            let next_id = next_level
                .texture
                .bindless_id(ResourceAccess::Read, 0)
                .ok_or(Error::MissingBindlessId("cv track next"))?;
            let mut pass = encoder.begin_compute_pass(Some("ephekta-cv-lk"));
            pass.set_pipeline(&pipeline);
            pass.set_bindings(
                &[prev_id, next_id, points_id, state_id],
                &[
                    w,
                    h,
                    count,
                    level | (u32::from(level + 1 < levels) << 8),
                    params.radius,
                    params.max_iterations,
                    params.epsilon.to_bits(),
                    params.min_eigen_threshold.to_bits(),
                ],
            );
            pass.declare_uses(&[
                ResourceUse::texture(&prev_level.texture, Access::READ | Access::SAMPLED),
                ResourceUse::texture(&next_level.texture, Access::READ | Access::SAMPLED),
                ResourceUse::buffer(points_buf, Access::READ),
                ResourceUse::buffer(state_buf, Access::READ | Access::WRITE),
            ]);
            pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
        }
        Ok(())
    }
}
