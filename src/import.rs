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

use ngpu::api::video::{PlanarVideoFrame, VideoFormat};
use ngpu::api::{
    Device, ExternalFence, ExternalHandle, ExternalPlane, ExternalTextureDesc, Texture,
    TextureFormat,
};

use crate::color::ColorMeta;
use crate::{Error, Result};

/// An imported planar video frame plus the color metadata describing it.
/// Composite it with [`crate::Frame::layer`] via
/// [`crate::LayerSource::Video`] using [`Self::frame`], or
/// [`crate::Frame::imported_layer`] directly.
pub struct ImportedFrame {
    frame: PlanarVideoFrame,
    meta: ColorMeta,
}

impl ImportedFrame {
    /// Import decoder output without copying.
    ///
    /// # Errors
    ///
    /// Odd/zero extent, external import unsupported on this backend, or
    /// the import itself fails (bad handle, modifier, or fence).
    pub fn new(
        device: &Device,
        format: VideoFormat,
        size: [u32; 2],
        meta: ColorMeta,
        handle: &ExternalHandle,
        acquire: Option<&ExternalFence>,
    ) -> Result<Self> {
        let frame =
            PlanarVideoFrame::from_external(device, format, size.into(), (handle, acquire))?;
        Ok(Self { frame, meta })
    }

    #[must_use]
    pub const fn frame(&self) -> &PlanarVideoFrame {
        &self.frame
    }

    #[must_use]
    pub const fn meta(&self) -> ColorMeta {
        self.meta
    }

    #[must_use]
    pub const fn size(&self) -> [u32; 2] {
        [self.frame.width(), self.frame.height()]
    }

    #[must_use]
    pub const fn format(&self) -> VideoFormat {
        self.frame.format()
    }
}

/// An imported single-plane RGBA texture plus its color metadata.
pub struct ImportedTexture {
    texture: Texture,
    meta: ColorMeta,
}

impl ImportedTexture {
    /// Import an external RGBA image without copying.
    ///
    /// # Errors
    ///
    /// Zero extent, external import unsupported, or import failure.
    pub fn new(
        device: &Device,
        size: [u32; 2],
        format: TextureFormat,
        meta: ColorMeta,
        handle: &ExternalHandle,
        acquire: Option<&ExternalFence>,
    ) -> Result<Self> {
        if size[0] == 0 || size[1] == 0 {
            return Err(Error::InvalidSize(size));
        }
        let planes = [ExternalPlane {
            width: size[0],
            height: size[1],
            format,
        }];
        let texture = device.import_texture(&ExternalTextureDesc {
            label: Some("ephekta-imported"),
            planes: &planes,
            handle,
            acquire,
        })?;
        Ok(Self { texture, meta })
    }

    #[must_use]
    pub const fn texture(&self) -> &Texture {
        &self.texture
    }

    #[must_use]
    pub const fn meta(&self) -> ColorMeta {
        self.meta
    }
}
