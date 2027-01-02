//! Zero-copy import of decoder output (Phase 2).
//!
//! The caller (Zexium) decodes into an external image — dma-buf on
//! Linux, a Win32 shared handle on Windows, an `IOSurface` on macOS —
//! and hands the handle to ephekta. ngpu imports it in place: no copy,
//! no upload. The imported planes feed the same composite path as
//! uploaded frames, so color conversion and blending are identical.
//!
//! Ownership: the external image stays owned by the caller. Drop the
//! [`ImportedFrame`] (and finish any frame using it) before releasing
//! or reusing the image behind the handle. If the producer signals
//! completion through a fence, pass it as `acquire`; ngpu waits for it
//! before first GPU use. `None` means the image is already readable.
//!
//! Verification status: CI covers only rejection paths (bogus
//! dma-buf, mismatched plane layout, odd/zero extent). A successful
//! zero-copy import from a real producer — decoder dma-buf with a
//! modifier, Win32 shared handle, `IOSurface`, acquire fence — is
//! not verified on any real device yet; hosted CI adapters
//! (lavapipe/WARP/paravirtual) cannot produce such images.

use crate::gpu::Texture;
use ngpu::api::device::Device;
use ngpu::api::resource::{
    ExternalFence, ExternalHandle, ExternalPlane, ExternalTextureDesc, TextureFormat,
};
use ngpu::api::video::{PlanarVideoFrame, VideoFormat};

use crate::color::ColorMeta;
use crate::{Error, Result};

/// An imported planar video frame plus the color metadata describing it.
/// Composite it with [`crate::Frame::layer`] via [`Self::source`], or
/// [`crate::Frame::imported_layer`] directly.
pub struct ImportedFrame<'d> {
    frame: ImportedPlanes<'d>,
    meta: ColorMeta,
}

enum ImportedPlanes<'d> {
    Two(PlanarVideoFrame<'d, 2>),
    Three(PlanarVideoFrame<'d, 3>),
}

impl<'d> ImportedFrame<'d> {
    /// Import decoder output without copying.
    ///
    /// # Errors
    ///
    /// Odd/zero extent, external import unsupported on this backend, or
    /// the import itself fails (bad handle, modifier, or fence).
    pub fn new(
        device: &Device<'d>,
        format: VideoFormat,
        size: [u32; 2],
        meta: ColorMeta,
        handle: &ExternalHandle,
        acquire: Option<&ExternalFence>,
    ) -> Result<Self> {
        let cap = device
            .capability_external_texture()
            .ok_or(Error::InvalidResource(
                "external texture import unsupported",
            ))?;
        let extent: (u32, u32) = size.into();
        let source = (handle, acquire);
        let frame = match format {
            VideoFormat::Nv12 => ImportedPlanes::Two(PlanarVideoFrame::from_external_nv12(
                device, cap, extent, source,
            )?),
            VideoFormat::P010 => ImportedPlanes::Two(PlanarVideoFrame::from_external_p010(
                device, cap, extent, source,
            )?),
            VideoFormat::Yuv420p => ImportedPlanes::Three(PlanarVideoFrame::from_external_yuv420p(
                device, cap, extent, source,
            )?),
        };
        Ok(Self { frame, meta })
    }

    /// This frame as a layer source; the plane count follows the
    /// imported format.
    #[must_use]
    pub const fn source(&self) -> crate::LayerSource<'d, '_> {
        match &self.frame {
            ImportedPlanes::Two(frame) => crate::LayerSource::Video2(frame),
            ImportedPlanes::Three(frame) => crate::LayerSource::Video3(frame),
        }
    }

    #[must_use]
    pub const fn meta(&self) -> ColorMeta {
        self.meta
    }

    #[must_use]
    pub const fn size(&self) -> [u32; 2] {
        match &self.frame {
            ImportedPlanes::Two(frame) => [frame.width(), frame.height()],
            ImportedPlanes::Three(frame) => [frame.width(), frame.height()],
        }
    }

    #[must_use]
    pub const fn format(&self) -> VideoFormat {
        match &self.frame {
            ImportedPlanes::Two(frame) => frame.format(),
            ImportedPlanes::Three(frame) => frame.format(),
        }
    }
}

/// An imported single-plane RGBA texture plus its color metadata.
pub struct ImportedTexture<'d> {
    texture: Texture<'d>,
    meta: ColorMeta,
}

impl<'d> ImportedTexture<'d> {
    /// Import an external RGBA image without copying.
    ///
    /// # Errors
    ///
    /// Zero extent, external import unsupported, or import failure.
    pub fn new(
        device: &Device<'d>,
        size: [u32; 2],
        format: TextureFormat,
        meta: ColorMeta,
        handle: &ExternalHandle,
        acquire: Option<&ExternalFence>,
    ) -> Result<Self> {
        if size[0] == 0 || size[1] == 0 {
            return Err(Error::InvalidSize(size));
        }
        let cap = device
            .capability_external_texture()
            .ok_or(Error::InvalidResource(
                "external texture import unsupported",
            ))?;
        let planes = [ExternalPlane {
            width: std::num::NonZeroU32::new(size[0]).ok_or(Error::InvalidSize(size))?,
            height: std::num::NonZeroU32::new(size[1]).ok_or(Error::InvalidSize(size))?,
            format,
        }];
        let texture = device
            .import_texture(
                ngpu::api::device::SlotPolicy::Wait,
                cap,
                &ExternalTextureDesc {
                    label: Some("ephekta-imported"),
                    planes: &planes,
                    handle,
                    acquire,
                },
            )?
            .erase_kind();
        Ok(Self { texture, meta })
    }

    #[must_use]
    pub const fn texture(&self) -> &Texture<'d> {
        &self.texture
    }

    #[must_use]
    pub const fn meta(&self) -> ColorMeta {
        self.meta
    }
}
