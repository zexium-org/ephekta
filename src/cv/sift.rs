//! SIFT scale-space detection and description (slice 7).
//!
//! Gaussian/DoG pyramid construction, 26-neighbour extrema
//! detection with quadratic refinement, contrast and edge
//! rejection, 36-bin orientation assignment (secondary peaks
//! included, at most four per extremum), and the standard
//! 4x4x8 = 128-element descriptor, all as Slang compute over
//! ngpu textures. Brute-force descriptor matching with Lowe's
//! ratio test and optional cross-check lives in
//! [`Ephekta::cv_sift_match`].
//!
//! The algorithm follows kornia-imgproc's `features::sift`
//! (itself an OpenCV-compatible SIFT): layer sigmas grow by
//! `2^(1/layers)`, the base image is assumed to carry 0.5 px
//! of blur, extrema are searched with a 5 px image border,
//! refinement runs at most five quadratic steps, orientation
//! uses a 36-bin histogram over a `4.5 * sigma` radius with
//! 0.8 peak ratio, and descriptors use trilinear voting,
//! 0.2 clamping, and renormalization. Differences from
//! kornia: the first octave is the input resolution (no 2x
//! upsampling), and gray values are floats around `[0, 1]`
//! where kornia works on `0..=255`, so the contrast
//! threshold applies in gray units (the extrema prefilter is
//! `0.5 * contrast / layers`, without kornia's `* 255`).
//! Adapted from kornia-rs
//! (<https://github.com/kornia/kornia-rs>), licensed under
//! the Apache License, Version 2.0; see `NOTICE` in the
//! repository root.
//!
//! Only keypoints and descriptors cross back to the CPU.
//! Detection and description submit and wait, like
//! [`Ephekta::cv_detect_points`].

#![expect(
    clippy::indexing_slicing,
    reason = "windows(2) pairs and kernel indices are bounded by construction"
)]
#![expect(
    clippy::suboptimal_flops,
    reason = "kernel and sigma math mirrors kornia exactly"
)]
#![expect(
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    reason = "sizes and sigmas are small exact values"
)]

mod detect;
mod matcher;
mod types;

pub use matcher::SiftMatch;
pub use types::{
    Candidate, DEFAULT_CAPACITY, IMG_BORDER, MAX_ORIENTATIONS, gaussian_kernel, incremental_sigma,
};
pub use types::{
    SIFT_DESCRIPTOR_LEN, SiftFeatures, SiftKeypoint, SiftOctave, SiftParams, SiftPyramid,
};

use std::time::Duration;

use ngpu::api::{Access, Buffer, BufferDesc, BufferFlags, BufferKind, ResourceAccess, ResourceUse};

use super::{BorderMode, GrayImage};
use crate::{Ephekta, Error, PipelineKind, Result};

impl Ephekta {
    /// Build the Gaussian/DoG scale space of a gray image.
    /// Fire and forget: later work on the queue is ordered
    /// after it.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCv`] for parameters outside their
    /// documented ranges; dispatch failure otherwise.
    pub fn cv_sift_pyramid(&self, src: &GrayImage, params: &SiftParams) -> Result<SiftPyramid> {
        params.validate()?;
        let octaves = params.octave_count(src.size());
        let mut result = Vec::with_capacity(octaves as usize);
        let mut base = src.clone();
        for octave in 0..octaves {
            let built = self.sift_octave(&base, params)?;
            if octave + 1 < octaves {
                // Next octave's base is the layer whose sigma
                // doubled, decimated by two.
                let seed = built
                    .gaussian
                    .get(params.layers as usize)
                    .ok_or(Error::InvalidCv("SIFT seed layer missing"))?;
                base = self.sift_downsample(seed)?;
            }
            result.push(built);
        }
        Ok(SiftPyramid { octaves: result })
    }

    fn sift_octave(&self, base: &GrayImage, params: &SiftParams) -> Result<SiftOctave> {
        let size = base.size();
        let mut gaussian = Vec::with_capacity(params.layers as usize + 3);
        let base_kernel = gaussian_kernel(incremental_sigma(params, 0));
        gaussian.push(self.cv_separable_filter(
            base,
            &base_kernel,
            &base_kernel,
            BorderMode::Reflect101,
            0.0,
        )?);
        for layer in 1..=params.layers + 2 {
            let kernel = gaussian_kernel(incremental_sigma(params, layer));
            let prev = gaussian
                .last()
                .ok_or(Error::InvalidCv("SIFT gaussian layer missing"))?;
            gaussian.push(self.cv_separable_filter(
                prev,
                &kernel,
                &kernel,
                BorderMode::Reflect101,
                0.0,
            )?);
        }
        let mut dog = Vec::with_capacity(params.layers as usize + 2);
        for pair in gaussian.windows(2) {
            dog.push(self.sift_subtract(&pair[1], &pair[0])?);
        }
        Ok(SiftOctave {
            size,
            gaussian,
            dog,
        })
    }

    /// Detect SIFT keypoints (with orientations, without
    /// descriptors), strongest response first.
    ///
    /// # Errors
    ///
    /// As [`Self::cv_sift_detect_and_compute`].
    pub fn cv_sift_detect(
        &self,
        src: &GrayImage,
        params: &SiftParams,
    ) -> Result<Vec<SiftKeypoint>> {
        Ok(self.cv_sift_detect_and_compute(src, params)?.keypoints)
    }

    /// Detect SIFT keypoints and compute their 128-element
    /// descriptors. Only keypoints and descriptors cross
    /// back to the CPU; this submits and waits.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCv`] for parameters outside their
    /// documented ranges, and when the number of refined
    /// extrema exceeds the candidate capacity
    /// (`max_keypoints`, or 65536 when unlimited): raise the
    /// contrast threshold or set a cap instead of receiving
    /// a silently partial set. Missing bindless id, buffer
    /// creation, pipeline, submit, or readback failure
    /// otherwise.
    pub fn cv_sift_detect_and_compute(
        &self,
        src: &GrayImage,
        params: &SiftParams,
    ) -> Result<SiftFeatures> {
        params.validate()?;
        let pyramid = self.cv_sift_pyramid(src, params)?;
        let capacity = if params.max_keypoints > 0 {
            params.max_keypoints
        } else {
            DEFAULT_CAPACITY
        };
        let mut candidates = Vec::new();
        for (octave, planes) in pyramid.octaves.iter().enumerate() {
            #[expect(clippy::cast_possible_truncation, reason = "octave count is at most 8")]
            let octave = octave as u32;
            for layer in 1..=params.layers {
                let found = self.sift_extrema(planes, octave, layer, params, capacity)?;
                candidates.extend(found);
                if candidates.len() > capacity as usize {
                    return Err(Error::InvalidCv(
                        "too many SIFT extrema; raise contrast threshold or set max_keypoints",
                    ));
                }
            }
        }
        // Strongest first before the cap, so truncation keeps
        // the best; ties break deterministically.
        candidates.sort_by(|a, b| {
            b.response
                .total_cmp(&a.response)
                .then(a.octave.cmp(&b.octave))
                .then(a.y.total_cmp(&b.y))
                .then(a.x.total_cmp(&b.x))
        });
        if params.max_keypoints > 0 {
            candidates.truncate(params.max_keypoints as usize);
        }
        self.sift_describe(&pyramid, &candidates, params)
    }

    fn sift_subtract(&self, a: &GrayImage, b: &GrayImage) -> Result<GrayImage> {
        let size = a.size();
        let dst = self.cv_create_gray(size)?;
        let dummy = self.sift_dummy_buffer()?;
        let counter = self.sift_dummy_counter()?;
        // The shader bounds-checks against params width/height
        // in every mode; zeros would make every thread return
        // and leave the DoG plane unwritten.
        #[expect(
            clippy::cast_precision_loss,
            reason = "image sizes are exact in f32 at practical scales"
        )]
        let pass_params = [size[0] as f32, size[1] as f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        self.sift_pass(
            &dst,
            &[a, b, a, a, a],
            &dummy,
            &counter,
            &dummy,
            &pass_params,
            0,
            size,
        )?;
        Ok(dst)
    }

    fn sift_downsample(&self, src: &GrayImage) -> Result<GrayImage> {
        let size = src.size();
        let dst_size = [size[0].div_ceil(2), size[1].div_ceil(2)];
        let dst = self.cv_create_gray(dst_size)?;
        let dummy = self.sift_dummy_buffer()?;
        let counter = self.sift_dummy_counter()?;
        #[expect(
            clippy::cast_precision_loss,
            reason = "image sizes are exact in f32 at practical scales"
        )]
        let pass_params = [
            dst_size[0] as f32,
            dst_size[1] as f32,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        self.sift_pass(
            &dst,
            &[src, src, src, src, src],
            &dummy,
            &counter,
            &dummy,
            &pass_params,
            1,
            dst_size,
        )?;
        Ok(dst)
    }

    pub(crate) fn sift_dummy_buffer(&self) -> Result<Buffer> {
        Ok(self.device.create_buffer(&BufferDesc {
            label: Some("ephekta-cv-sift-dummy"),
            size: 16,
            kind: BufferKind::Scattered,
            element_stride: Some(16),
            flags: BufferFlags::COPY_SRC,
        })?)
    }

    pub(crate) fn sift_dummy_counter(&self) -> Result<Buffer> {
        Ok(self.device.create_buffer(&BufferDesc {
            label: Some("ephekta-cv-sift-dummy-counter"),
            size: 4,
            kind: BufferKind::Scattered,
            element_stride: Some(4),
            flags: BufferFlags::COPY_SRC,
        })?)
    }

    pub(crate) fn sift_buffer(&self, label: &str, float4_count: u32) -> Result<Buffer> {
        Ok(self.device.create_buffer(&BufferDesc {
            label: Some(label),
            size: u64::from(float4_count.max(1)) * 16,
            kind: BufferKind::Scattered,
            element_stride: Some(16),
            flags: BufferFlags::COPY_SRC,
        })?)
    }

    /// Record one `cv_sift.slang` dispatch and submit it.
    /// `params` rows: `[width, height, count, layer]` and
    /// `[threshold, contrast, edge, sigma]` (mode-specific).
    #[expect(
        clippy::too_many_arguments,
        reason = "one dispatch carries dst, five planes, three buffers, params, mode, and size"
    )]
    pub(crate) fn sift_pass(
        &self,
        dst: &GrayImage,
        planes: &[&GrayImage; 5],
        points: &Buffer,
        counter: &Buffer,
        desc: &Buffer,
        params: &[f32; 8],
        mode: u32,
        dispatch: [u32; 2],
    ) -> Result<()> {
        let params_buf = self.sift_buffer("ephekta-cv-sift-params", 2)?;
        let mut raw = Vec::with_capacity(32);
        for value in params {
            raw.extend_from_slice(&value.to_le_bytes());
        }
        self.queue.write_buffer(&params_buf, 0, &raw)?;

        let dst_id = dst
            .texture
            .bindless_id(ResourceAccess::Write, 0)
            .ok_or(Error::MissingBindlessId("cv sift dst"))?;
        let mut ids = vec![dst_id];
        for plane in planes {
            ids.push(
                plane
                    .texture
                    .bindless_id(ResourceAccess::Read, 0)
                    .ok_or(Error::MissingBindlessId("cv sift plane"))?,
            );
        }
        // ReadWrite (UAV) for every buffer the shader declares
        // Scattered: an SRV slot read as UAV is the
        // planes.slang bug of ephekta #38.
        ids.push(
            points
                .bindless_id(ResourceAccess::ReadWrite)
                .ok_or(Error::MissingBindlessId("cv sift points"))?,
        );
        ids.push(
            counter
                .bindless_id(ResourceAccess::ReadWrite)
                .ok_or(Error::MissingBindlessId("cv sift counter"))?,
        );
        ids.push(
            desc.bindless_id(ResourceAccess::ReadWrite)
                .ok_or(Error::MissingBindlessId("cv sift desc"))?,
        );
        ids.push(
            params_buf
                .bindless_id(ResourceAccess::Read)
                .ok_or(Error::MissingBindlessId("cv sift params"))?,
        );
        let pipeline = self.pipelines.get(PipelineKind::CvSift)?;
        let mut encoder = self.device.create_command_encoder(Some("ephekta-cv-sift"));
        {
            let mut pass = encoder.begin_compute_pass(Some("ephekta-cv-sift"));
            pass.set_pipeline(&pipeline);
            pass.set_bindings(&ids, &[mode]);
            let mut uses = vec![ResourceUse::texture(&dst.texture, Access::WRITE)];
            for plane in planes {
                uses.push(ResourceUse::texture(
                    &plane.texture,
                    Access::READ | Access::SAMPLED,
                ));
            }
            uses.push(ResourceUse::buffer(points, Access::READ | Access::WRITE));
            uses.push(ResourceUse::buffer(counter, Access::READ | Access::WRITE));
            uses.push(ResourceUse::buffer(desc, Access::READ | Access::WRITE));
            uses.push(ResourceUse::buffer(&params_buf, Access::READ));
            pass.declare_uses(&uses);
            pass.dispatch_workgroups(dispatch[0].div_ceil(16), dispatch[1].div_ceil(16), 1);
        }
        self.queue.submit([encoder.finish()?])?;
        Ok(())
    }

    pub(crate) fn sift_wait(&self) -> Result<()> {
        // A zero-size readback on a fresh buffer orders after
        // all prior work on the queue; simpler: submit an
        // empty encoder and wait on it.
        let encoder = self
            .device
            .create_command_encoder(Some("ephekta-cv-sift-wait"));
        let index = self.queue.submit([encoder.finish()?])?;
        self.queue.wait_timeout(index, Duration::from_secs(30))?;
        Ok(())
    }
}
