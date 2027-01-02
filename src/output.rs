use crate::gpu::Texture;
use crate::{
    ColorMeta, Ephekta, Error, FrameStats, HdrMetadata, PipelineKind, Result, SharedTexture,
    SubmissionIndex, VideoFormat, planar_plane_layout,
};
use ngpu::api::device::Maintain;
use ngpu::api::encoder::{BufferUse, ResourceUse, TextureUse};
use ngpu::api::resource::{BufferUsage, ResourceAccess, TextureFormat, TextureKind};
use std::time::Duration;

/// Internal result of [`crate::Frame::finish_impl`]: the pooled output
/// texture is present only for [`crate::Frame::finish`]; a caller-owned
/// target stays with the caller.
pub struct Finished<'d> {
    pub(crate) texture: Option<SharedTexture<'d>>,
    pub(crate) size: [u32; 2],
    pub(crate) meta: ColorMeta,
    pub(crate) fence: SubmissionIndex<'d>,
    pub(crate) stats: FrameStats,
}

/// Reject output targets the output pass cannot write correctly.
/// Checked before encoding so a bad target costs no GPU work and
/// leaves temporal history untouched.
pub fn validate_output_target(target: &Texture<'_>, size: [u32; 2]) -> Result<()> {
    if [target.width(), target.height()] != size {
        return Err(Error::InvalidOutputTarget(
            "size does not match the finished frame size",
        ));
    }
    if target.mip_levels() != 1 {
        return Err(Error::InvalidOutputTarget(
            "target must have a single mip level",
        ));
    }
    match target.format() {
        TextureFormat::Rgba16Float
        | TextureFormat::Rgba32Float
        | TextureFormat::Rgba8Unorm
        | TextureFormat::Bgra8Unorm => {}
        TextureFormat::Rgba8UnormSrgb | TextureFormat::Bgra8UnormSrgb => {
            return Err(Error::InvalidOutputTarget(
                "sRGB target would double-encode; use the Unorm format",
            ));
        }
        _ => {
            return Err(Error::InvalidOutputTarget(
                "format must be Rgba16Float, Rgba32Float, Rgba8Unorm, or Bgra8Unorm",
            ));
        }
    }
    match target.kind() {
        TextureKind::Direct | TextureKind::DirectInterpolated => {}
        TextureKind::Interpolated => {
            return Err(Error::InvalidOutputTarget(
                "target must be Direct or DirectInterpolated (storage-writable)",
            ));
        }
    }
    if target.bindless_id(ResourceAccess::Write, 0).is_none() {
        return Err(Error::InvalidOutputTarget(
            "target has no storage-write bindless id",
        ));
    }
    Ok(())
}

/// 4:2:0 chroma is half resolution, so planar output needs an even
/// finished size.
pub const fn validate_planar_size(size: [u32; 2]) -> Result<()> {
    if !size[0].is_multiple_of(2) || !size[1].is_multiple_of(2) {
        return Err(Error::InvalidOutputTarget(
            "planar output needs an even finished size",
        ));
    }
    Ok(())
}

/// Reject planar plane sets the encode pass cannot write correctly.
/// Checked before encoding, like [`validate_output_target`].
pub fn validate_planar_planes(
    format: VideoFormat,
    planes: &[Texture<'_>],
    size: [u32; 2],
) -> Result<()> {
    validate_planar_size(size)?;
    let layout = planar_plane_layout(format, size);
    if planes.len() != layout.len() {
        return Err(Error::InvalidOutputTarget(
            "plane count does not match the planar format",
        ));
    }
    for (plane, (plane_size, formats)) in planes.iter().zip(&layout) {
        if [plane.width(), plane.height()] != *plane_size {
            return Err(Error::InvalidOutputTarget(
                "plane size does not match the planar layout",
            ));
        }
        if plane.mip_levels() != 1 {
            return Err(Error::InvalidOutputTarget(
                "planes must have a single mip level",
            ));
        }
        if !formats.contains(&plane.format()) {
            return Err(Error::InvalidOutputTarget(
                "plane format does not match the planar layout",
            ));
        }
        match plane.kind() {
            TextureKind::Direct | TextureKind::DirectInterpolated => {}
            TextureKind::Interpolated => {
                return Err(Error::InvalidOutputTarget(
                    "planes must be Direct or DirectInterpolated (storage-writable)",
                ));
            }
        }
        if plane.bindless_id(ResourceAccess::Write, 0).is_none() {
            return Err(Error::InvalidOutputTarget(
                "plane has no storage-write bindless id",
            ));
        }
    }
    Ok(())
}

/// Frame finished into a caller-owned target texture.
///
/// Returned by [`crate::Frame::finish_to`]. The texture stays with the
/// caller; this carries its color metadata and completion fence.
/// GPU work may still be in flight: see [`crate::TargetFrame::fence`].
#[derive(Debug, Clone, Copy)]
pub struct TargetFrame<'d> {
    pub(crate) meta: ColorMeta,
    pub(crate) fence: SubmissionIndex<'d>,
    pub(crate) stats: FrameStats,
}

impl<'d> TargetFrame<'d> {
    /// Color metadata of the finished frame in the target texture.
    #[must_use]
    pub const fn meta(&self) -> ColorMeta {
        self.meta
    }

    /// Static HDR metadata attached via [`crate::FrameDesc::with_hdr`],
    /// when set. Same value as `meta().hdr`.
    #[must_use]
    pub const fn hdr(&self) -> Option<HdrMetadata> {
        self.meta.hdr
    }

    /// Completion fence for the submission that wrote the target.
    /// Later submissions on the same queue are ordered after it; wait
    /// on it before use from another queue, device, or external
    /// consumer (present, encoder).
    pub const fn fence(&self) -> SubmissionIndex<'d> {
        self.fence
    }

    /// Encoding statistics for this frame (see [`FrameStats`]).
    #[must_use]
    pub const fn stats(&self) -> FrameStats {
        self.stats
    }

    /// Whether this frame's GPU work has completed. Never blocks.
    #[must_use]
    pub fn is_complete(&self, fx: &Ephekta<'d>) -> bool {
        fx.is_complete(self.fence)
    }

    /// Wait at most `timeout` for this frame to complete. Expiry does
    /// not cancel the submission; waiting again is allowed.
    ///
    /// # Errors
    ///
    /// Timeout or device loss while waiting.
    pub fn wait_timeout(&self, fx: &Ephekta<'d>, timeout: Duration) -> Result<()> {
        fx.wait_fence(self.fence, timeout)
    }

    /// Wait until this frame completes.
    ///
    /// # Errors
    ///
    /// Device loss while waiting.
    pub fn wait(&self, fx: &Ephekta<'d>) -> Result<()> {
        Ok(fx.queue.poll(Maintain::WaitForSubmission(self.fence))?)
    }
}

/// Frame finished into planar encoder planes.
///
/// Returned by [`crate::Frame::finish_planar`]. The plane textures are
/// owned by this value (not pooled). GPU work may still be in
/// flight: see [`crate::PlanarOutputFrame::fence`].
pub struct PlanarOutputFrame<'d> {
    pub(crate) planes: Vec<Texture<'d>>,
    pub(crate) format: VideoFormat,
    pub(crate) size: [u32; 2],
    pub(crate) meta: ColorMeta,
    pub(crate) fence: SubmissionIndex<'d>,
    pub(crate) stats: FrameStats,
}

impl<'d> PlanarOutputFrame<'d> {
    /// Plane textures in ngpu video layout order (NV12: Y, UV;
    /// YUV420P: Y, U, V; P010: Y, UV packed bytes).
    #[must_use]
    pub fn planes(&self) -> &[Texture<'d>] {
        &self.planes
    }

    #[must_use]
    pub const fn format(&self) -> VideoFormat {
        self.format
    }

    /// Finished frame size (the luma plane size).
    #[must_use]
    pub const fn size(&self) -> [u32; 2] {
        self.size
    }

    /// Color metadata of the signal in the planes.
    #[must_use]
    pub const fn meta(&self) -> ColorMeta {
        self.meta
    }

    /// Static HDR metadata attached via [`crate::FrameDesc::with_hdr`],
    /// when set. Same value as `meta().hdr`.
    #[must_use]
    pub const fn hdr(&self) -> Option<HdrMetadata> {
        self.meta.hdr
    }

    /// Completion fence for the submission that wrote the planes.
    /// Later submissions on the same queue are ordered after it; wait
    /// on it before use from another queue, device, or external
    /// consumer (encoder).
    pub const fn fence(&self) -> SubmissionIndex<'d> {
        self.fence
    }

    /// Encoding statistics for this frame (see [`FrameStats`]).
    #[must_use]
    pub const fn stats(&self) -> FrameStats {
        self.stats
    }

    /// Whether this frame's GPU work has completed. Never blocks.
    #[must_use]
    pub fn is_complete(&self, fx: &Ephekta<'d>) -> bool {
        fx.is_complete(self.fence)
    }

    /// Wait at most `timeout` for this frame to complete. Expiry does
    /// not cancel the submission; waiting again is allowed.
    ///
    /// # Errors
    ///
    /// Timeout or device loss while waiting.
    pub fn wait_timeout(&self, fx: &Ephekta<'d>, timeout: Duration) -> Result<()> {
        fx.wait_fence(self.fence, timeout)
    }

    /// Wait until this frame completes.
    ///
    /// # Errors
    ///
    /// Device loss while waiting.
    pub fn wait(&self, fx: &Ephekta<'d>) -> Result<()> {
        Ok(fx.queue.poll(Maintain::WaitForSubmission(self.fence))?)
    }

    /// Read the planes back as tightly packed bytes, one `Vec` per
    /// plane in [`Self::planes`] order (verification / CPU encoder
    /// input). The readback is submitted on the same queue after
    /// this frame and waited on, so no prior
    /// [`crate::PlanarOutputFrame::wait`] is needed.
    ///
    /// # Errors
    ///
    /// Missing bindless id, submit, or readback failure; on first
    /// readback, readback shader compilation failure (pipelines
    /// are lazy; see [`crate::PipelineCache`]).
    pub fn read_planes(&self, fx: &Ephekta<'d>) -> Result<Vec<Vec<u8>>> {
        let mut out = Vec::with_capacity(self.planes.len());
        for plane in &self.planes {
            out.push(read_plane_bytes(fx, plane)?);
        }
        Ok(out)
    }
}

/// Read one plane texture back as tightly packed bytes through the
/// float readback pass, converting unorm channels back to bytes.
pub fn read_plane_bytes<'d>(fx: &Ephekta<'d>, plane: &Texture<'d>) -> Result<Vec<u8>> {
    let [w, h] = [plane.width(), plane.height()];
    let channels = match plane.format() {
        TextureFormat::R8Unorm => 1usize,
        TextureFormat::Rg8Unorm => 2,
        TextureFormat::Rgba8Unorm => 4,
        _ => {
            return Err(Error::InvalidOutputTarget(
                "plane format cannot be read back as bytes",
            ));
        }
    };
    let bytes = u64::from(w) * u64::from(h) * 16;
    let staging = crate::gpu::create_buffer(
        &fx.device,
        Some("ephekta-planar-readback"),
        bytes.max(16),
        16,
        BufferUsage::COPY_SRC,
    )?;
    let source_id = plane
        .bindless_id(ResourceAccess::Read, 0)
        .ok_or(Error::MissingBindlessId("planar plane"))?;
    let output_id = staging
        .bindless_id(ResourceAccess::Write)
        .ok_or(Error::MissingBindlessId("staging"))?;
    let mut encoder = crate::gpu::encoder(&fx.device, Some("ephekta-planar-readback"));
    {
        let pass = crate::gpu::begin_compute(&mut encoder, Some("ephekta-planar-readback"));
        let mut pass = pass.set_pipeline(&fx.pipelines.get(PipelineKind::Readback)?);
        pass.set_bindings(
            &[source_id, output_id],
            ngpu::api::encoder::PushWords::new([w, h]),
        );
        pass.declare_uses(&[
            ResourceUse::texture(plane, TextureUse::COMPUTE_SAMPLED_READ),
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
    let mut packed = Vec::with_capacity(pixels.len() * channels);
    for chunk in pixels {
        let (words, _) = chunk.as_chunks::<4>();
        for word in words.iter().take(channels) {
            let value = f32::from_le_bytes(*word);
            #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            packed.push((value.clamp(0.0, 1.0) * 255.0).round() as u8);
        }
    }
    Ok(packed)
}

/// Finished frame. The texture is pooled; dropping returns it.
/// Do not retain cloned references to it (contents change on reuse).
/// GPU work may still be in flight: see [`crate::OutputFrame::fence`].
pub struct OutputFrame<'d> {
    pub(crate) texture: SharedTexture<'d>,
    pub(crate) size: [u32; 2],
    pub(crate) meta: ColorMeta,
    pub(crate) fence: SubmissionIndex<'d>,
    pub(crate) stats: FrameStats,
}

impl<'d> OutputFrame<'d> {
    #[must_use]
    pub fn texture(&self) -> &Texture<'d> {
        self.texture.texture()
    }

    /// Completion fence for the submission that produced this frame.
    /// Later submissions on the same queue are ordered after it; wait
    /// on it before use from another queue, device, or external
    /// consumer (present, encoder).
    pub const fn fence(&self) -> SubmissionIndex<'d> {
        self.fence
    }

    /// Encoding statistics for this frame (see [`FrameStats`]).
    #[must_use]
    pub const fn stats(&self) -> FrameStats {
        self.stats
    }

    /// Whether this frame's GPU work has completed. Never blocks.
    #[must_use]
    pub fn is_complete(&self, fx: &Ephekta<'d>) -> bool {
        fx.is_complete(self.fence)
    }

    /// Wait at most `timeout` for this frame to complete. Expiry does
    /// not cancel the submission; waiting again is allowed.
    ///
    /// # Errors
    ///
    /// Timeout or device loss while waiting.
    pub fn wait_timeout(&self, fx: &Ephekta<'d>, timeout: Duration) -> Result<()> {
        fx.wait_fence(self.fence, timeout)
    }

    /// Wait until this frame completes.
    ///
    /// # Errors
    ///
    /// Device loss while waiting.
    pub fn wait(&self, fx: &Ephekta<'d>) -> Result<()> {
        Ok(fx.queue.poll(Maintain::WaitForSubmission(self.fence))?)
    }

    #[must_use]
    pub const fn size(&self) -> [u32; 2] {
        self.size
    }

    #[must_use]
    pub const fn meta(&self) -> ColorMeta {
        self.meta
    }

    /// Static HDR metadata attached via [`crate::FrameDesc::with_hdr`],
    /// when set. Same value as `meta().hdr`.
    #[must_use]
    pub const fn hdr(&self) -> Option<HdrMetadata> {
        self.meta.hdr
    }

    /// Read RGBA values as `f32` (verification / preview). The readback
    /// is submitted on the same queue after this frame and waited on,
    /// so no prior [`crate::OutputFrame::wait`] is needed.
    ///
    /// # Errors
    ///
    /// Missing bindless id, submit, or readback failure; on first
    /// readback, readback shader compilation failure (pipelines
    /// are lazy; see [`crate::PipelineCache`]).
    pub fn read_pixels(&self, fx: &Ephekta<'d>) -> Result<Vec<[f32; 4]>> {
        let [w, h] = self.size;
        let bytes = u64::from(w) * u64::from(h) * 16;
        let staging = crate::gpu::create_buffer(
            &fx.device,
            Some("ephekta-readback"),
            bytes.max(16),
            16,
            BufferUsage::COPY_SRC,
        )?;
        let source_id = self
            .texture()
            .bindless_id(ResourceAccess::Read, 0)
            .ok_or(Error::MissingBindlessId("output"))?;
        let output_id = staging
            .bindless_id(ResourceAccess::Write)
            .ok_or(Error::MissingBindlessId("staging"))?;
        let mut encoder = crate::gpu::encoder(&fx.device, Some("ephekta-readback"));
        {
            let pass = crate::gpu::begin_compute(&mut encoder, Some("ephekta-readback"));
            let mut pass = pass.set_pipeline(&fx.pipelines.get(PipelineKind::Readback)?);
            pass.set_bindings(
                &[source_id, output_id],
                ngpu::api::encoder::PushWords::new([w, h]),
            );
            pass.declare_uses(&[
                ResourceUse::texture(self.texture(), TextureUse::COMPUTE_SAMPLED_READ),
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
            .map(|c| {
                let (words, _) = c.as_chunks::<4>();
                let mut px = [0.0f32; 4];
                for (dst, src) in px.iter_mut().zip(words) {
                    *dst = f32::from_le_bytes(*src);
                }
                px
            })
            .collect())
    }
}
