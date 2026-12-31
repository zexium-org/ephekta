//! Canny edge detection over gray images (slice 6).
//!
//! Kornia-imgproc's `canny` is byte-for-byte with
//! `cv2.Canny` on u8 images (aperture 3); ephekta quantizes
//! gray values to 256 levels first (as in
//! [`super::enhance`]) and keeps the integer pipeline:
//! Sobel gradients, L1/L2 magnitude, `OpenCV`'s fixed-point
//! sector non-maximum suppression, and hysteresis
//! reachability. Adapted from kornia-rs
//! (<https://github.com/kornia/kornia-rs>), licensed under
//! the Apache License, Version 2.0; see `NOTICE` in the
//! repository root.

use std::time::Duration;

use ngpu::api::{Access, Buffer, ResourceAccess, ResourceUse};

use super::GrayImage;
use super::reference::enhance::canny_thresholds;
use crate::{Ephekta, Error, PipelineKind, Result};

impl Ephekta {
    /// Canny edge detection of a gray image, same size out:
    /// `1.0` on edges, `0.0` elsewhere.
    ///
    /// `low_thresh` / `high_thresh` are in 0..=255
    /// Sobel-magnitude units (the quantized-level scale, as
    /// in kornia/cv2; 50/150 is typical), not gray-value
    /// units. Reversed thresholds are swapped; with
    /// `l2_gradient` they are clamped to 32767 and squared
    /// against the squared magnitude, mirroring kornia.
    ///
    /// Hysteresis is a relaunch loop: sweeps repeat until
    /// one converts no candidate, which proves the
    /// reachability fixpoint. This submits and waits per
    /// sweep batch, so Canny is a synchronization point,
    /// unlike the fire-and-forget response kernels.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCv`] for non-finite thresholds;
    /// missing bindless id, buffer/texture creation,
    /// pipeline, submit, or readback failure otherwise.
    pub fn cv_canny(
        &self,
        src: &GrayImage,
        low_thresh: f32,
        high_thresh: f32,
        l2_gradient: bool,
    ) -> Result<GrayImage> {
        if !low_thresh.is_finite() || !high_thresh.is_finite() {
            return Err(Error::InvalidCv("Canny thresholds must be finite"));
        }
        let (low, high) = canny_thresholds(low_thresh, high_thresh, l2_gradient);
        let size = src.size();
        let pixels = size[0].saturating_mul(size[1]);
        let dst = self.cv_create_gray(size)?;
        let mag = self.cv_create_u32_buffer("ephekta-cv-canny-mag", pixels)?;
        let grad = self.cv_create_u32_buffer("ephekta-cv-canny-grad", pixels)?;
        let labels = self.cv_create_u32_buffer("ephekta-cv-canny-labels", pixels)?;
        let changed = self.cv_create_u32_buffer("ephekta-cv-canny-changed", 1)?;
        let l2 = u32::from(l2_gradient);

        // Sobel + magnitude, NMS, then the first hysteresis
        // sweep, in one submission.
        let mut encoder = self.device.create_command_encoder(Some("ephekta-cv-canny"));
        self.cv_canny_pass(
            &mut encoder,
            &dst,
            src,
            &mag,
            &grad,
            &labels,
            &changed,
            size,
            0,
            low,
            high,
            l2,
        )?;
        self.cv_canny_pass(
            &mut encoder,
            &dst,
            src,
            &mag,
            &grad,
            &labels,
            &changed,
            size,
            1,
            low,
            high,
            l2,
        )?;
        encoder.clear_buffer(&changed, 0, None);
        self.cv_canny_pass(
            &mut encoder,
            &dst,
            src,
            &mag,
            &grad,
            &labels,
            &changed,
            size,
            2,
            low,
            high,
            l2,
        )?;
        let index = self.queue.submit([encoder.finish()?])?;
        self.queue.wait_timeout(index, Duration::from_secs(30))?;

        self.cv_canny_hysteresis(
            &dst, src, &mag, &grad, &labels, &changed, size, low, high, l2,
        )?;

        let mut encoder = self
            .device
            .create_command_encoder(Some("ephekta-cv-canny-finalize"));
        self.cv_canny_pass(
            &mut encoder,
            &dst,
            src,
            &mag,
            &grad,
            &labels,
            &changed,
            size,
            3,
            low,
            high,
            l2,
        )?;
        self.queue.submit([encoder.finish()?])?;
        Ok(dst)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one sweep carries dst, src, four buffers, size, and thresholds"
    )]
    fn cv_canny_hysteresis(
        &self,
        dst: &GrayImage,
        src: &GrayImage,
        mag: &Buffer,
        grad: &Buffer,
        labels: &Buffer,
        changed: &Buffer,
        size: [u32; 2],
        low: i32,
        high: i32,
        l2: u32,
    ) -> Result<()> {
        let pixels = size[0].saturating_mul(size[1]);
        // Relaunch until a sweep converts nothing. Every
        // converting sweep converts at least one candidate,
        // so `pixels` bounds the rounds.
        let mut rounds = 0u32;
        loop {
            let mut raw = [0u8; 4];
            self.queue.read_buffer(changed, 0, &mut raw)?;
            if u32::from_le_bytes(raw) == 0 {
                break;
            }
            rounds += 1;
            if rounds > pixels {
                return Err(Error::InvalidCv("Canny hysteresis did not converge"));
            }
            let mut encoder = self
                .device
                .create_command_encoder(Some("ephekta-cv-canny-hysteresis"));
            encoder.clear_buffer(changed, 0, None);
            self.cv_canny_pass(
                &mut encoder,
                dst,
                src,
                mag,
                grad,
                labels,
                changed,
                size,
                2,
                low,
                high,
                l2,
            )?;
            let index = self.queue.submit([encoder.finish()?])?;
            self.queue.wait_timeout(index, Duration::from_secs(30))?;
        }

        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one pass carries dst, src, four buffers, size, mode, and thresholds"
    )]
    fn cv_canny_pass(
        &self,
        encoder: &mut ngpu::api::CommandEncoder,
        dst: &GrayImage,
        src: &GrayImage,
        mag: &Buffer,
        grad: &Buffer,
        labels: &Buffer,
        changed: &Buffer,
        size: [u32; 2],
        mode: u32,
        low: i32,
        high: i32,
        l2: u32,
    ) -> Result<()> {
        let dst_id = dst
            .texture
            .bindless_id(ResourceAccess::Write, 0)
            .ok_or(Error::MissingBindlessId("cv canny dst"))?;
        let src_id = src
            .texture
            .bindless_id(ResourceAccess::Read, 0)
            .ok_or(Error::MissingBindlessId("cv canny src"))?;
        let mag_id = mag
            .bindless_id(ResourceAccess::ReadWrite)
            .ok_or(Error::MissingBindlessId("cv canny mag"))?;
        let grad_id = grad
            .bindless_id(ResourceAccess::ReadWrite)
            .ok_or(Error::MissingBindlessId("cv canny grad"))?;
        // ReadWrite (UAV): the shader declares labels/changed
        // as Scattered<Interlocked<uint>>; an SRV slot read
        // as UAV is the planes.slang bug of ephekta #38.
        let labels_id = labels
            .bindless_id(ResourceAccess::ReadWrite)
            .ok_or(Error::MissingBindlessId("cv canny labels"))?;
        let changed_id = changed
            .bindless_id(ResourceAccess::ReadWrite)
            .ok_or(Error::MissingBindlessId("cv canny changed"))?;
        let pipeline = self.pipelines.get(PipelineKind::CvCanny)?;
        let mut pass = encoder.begin_compute_pass(Some("ephekta-cv-canny"));
        pass.set_pipeline(&pipeline);
        pass.set_bindings(
            &[dst_id, src_id, mag_id, grad_id, labels_id, changed_id],
            &[
                size[0],
                size[1],
                mode,
                low.cast_unsigned(),
                high.cast_unsigned(),
                l2,
            ],
        );
        pass.declare_uses(&[
            ResourceUse::texture(&dst.texture, Access::WRITE),
            ResourceUse::texture(&src.texture, Access::READ | Access::SAMPLED),
            ResourceUse::buffer(mag, Access::READ | Access::WRITE),
            ResourceUse::buffer(grad, Access::READ | Access::WRITE),
            ResourceUse::buffer(labels, Access::READ | Access::WRITE),
            ResourceUse::buffer(changed, Access::READ | Access::WRITE),
        ]);
        pass.dispatch_workgroups(size[0].div_ceil(16), size[1].div_ceil(16), 1);
        Ok(())
    }
}
