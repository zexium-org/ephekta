use crate::{
    ColorMeta, Error, HdrMetadata, Matrix, Output, Result, ToneMap, Transfer, VideoFormat,
    WorkingSpace,
};
use ngpu::api::resource::TextureFormat;

/// Description of one frame.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct FrameDesc {
    pub size: [u32; 2],
    pub working: WorkingSpace,
    pub output: Output,
    pub tone_map: ToneMap,
    /// Static HDR metadata attached to the finished frame's
    /// [`ColorMeta`] (see [`crate::FrameDesc::with_hdr`]).
    pub hdr: Option<HdrMetadata>,
}

impl FrameDesc {
    /// Defaults: [`WorkingSpace::Linear709`], [`Output::SdrSrgb`],
    /// [`ToneMap::Auto`]. Adjust with the `with_*` methods; struct
    /// literals are not part of the API.
    #[must_use]
    pub const fn new(size: [u32; 2]) -> Self {
        Self {
            size,
            working: WorkingSpace::Linear709,
            output: Output::SdrSrgb,
            tone_map: ToneMap::Auto,
            hdr: None,
        }
    }

    #[must_use]
    pub const fn with_size(mut self, size: [u32; 2]) -> Self {
        self.size = size;
        self
    }

    #[must_use]
    pub const fn with_working(mut self, working: WorkingSpace) -> Self {
        self.working = working;
        self
    }

    #[must_use]
    pub const fn with_output(mut self, output: Output) -> Self {
        self.output = output;
        self
    }

    #[must_use]
    pub const fn with_tone_map(mut self, tone_map: ToneMap) -> Self {
        self.tone_map = tone_map;
        self
    }

    /// Attach static HDR metadata (mastering volume, `MaxCLL`,
    /// `MaxFALL`) to the finished frame. It is carried verbatim
    /// into [`crate::OutputFrame::meta`] / [`crate::TargetFrame::meta`]; ephekta
    /// does not measure content light levels, so the values are
    /// the caller's claim about the output (meaningful for the
    /// HDR outputs; attached as given for any output).
    #[must_use]
    pub const fn with_hdr(mut self, hdr: HdrMetadata) -> Self {
        self.hdr = Some(hdr);
        self
    }
}

/// Planar encoder output: pixel format plus the color metadata of
/// the signal written into the planes. Used by
/// [`crate::Frame::finish_planar`] / [`crate::Frame::finish_to_planar`].
///
/// The finished frame size must be even in both axes (4:2:0 chroma
/// is half resolution). Chroma is downsampled by bilinear sampling
/// the full-resolution chroma at each texel's sited center
/// (`meta.chroma_siting`), the same kernel the composite pass uses
/// to upsample, so a planar round trip is consistent. Alpha is not
/// carried: planar formats have no alpha channel.
///
/// Tone mapping follows [`crate::FrameDesc::tone_map`]: [`ToneMap::Auto`]
/// resolves to ACES for SDR transfers (BT.709 / sRGB) and none for
/// PQ / HLG. [`crate::FrameDesc::output`] does not apply to planar output;
/// the transfer comes from `meta`. PQ keeps the working-space
/// convention 1.0 = 1000 nits, HLG scene white 1.0.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PlanarOutputDesc {
    pub format: VideoFormat,
    pub meta: ColorMeta,
}

impl PlanarOutputDesc {
    #[must_use]
    pub const fn new(format: VideoFormat, meta: ColorMeta) -> Self {
        Self { format, meta }
    }

    /// NV12, BT.709 limited (the common SDR encoder input).
    #[must_use]
    pub const fn nv12_bt709_limited() -> Self {
        Self::new(VideoFormat::Nv12, ColorMeta::bt709_limited())
    }

    /// YUV420P, BT.709 limited.
    #[must_use]
    pub const fn yuv420p_bt709_limited() -> Self {
        Self::new(VideoFormat::Yuv420p, ColorMeta::bt709_limited())
    }

    /// P010, BT.2020 PQ limited (HDR10-style encoder input).
    #[must_use]
    pub const fn p010_bt2020_pq_limited() -> Self {
        Self::new(VideoFormat::P010, ColorMeta::bt2020_pq_limited())
    }

    #[must_use]
    pub const fn with_format(mut self, format: VideoFormat) -> Self {
        self.format = format;
        self
    }

    #[must_use]
    pub const fn with_meta(mut self, meta: ColorMeta) -> Self {
        self.meta = meta;
        self
    }

    /// Code bits per sample: 10 for P010, 8 otherwise.
    #[must_use]
    pub const fn bits(self) -> u32 {
        match self.format {
            VideoFormat::P010 => 10,
            VideoFormat::Nv12 | VideoFormat::Yuv420p => 8,
        }
    }

    pub(crate) const fn validate(self) -> Result<()> {
        if matches!(self.meta.matrix, Matrix::Identity) {
            return Err(Error::InvalidOutputTarget(
                "planar output needs a YCbCr matrix, not Identity",
            ));
        }
        if matches!(self.meta.transfer, Transfer::Linear) {
            return Err(Error::InvalidOutputTarget(
                "planar output needs a nonlinear transfer, not Linear",
            ));
        }
        Ok(())
    }
}

/// Expected plane layout for planar output: `(size, formats, mode)`
/// per plane. `formats` lists acceptable texture formats (P010
/// planes may be packed bytes or true 16-bit views); the shader mode
/// follows the format actually supplied.
pub fn planar_plane_layout(
    format: VideoFormat,
    size: [u32; 2],
) -> Vec<([u32; 2], &'static [TextureFormat])> {
    let half = [size[0] / 2, size[1] / 2];
    match format {
        VideoFormat::Nv12 => vec![
            (size, &[TextureFormat::R8Unorm][..]),
            (half, &[TextureFormat::Rg8Unorm][..]),
        ],
        VideoFormat::Yuv420p => vec![
            (size, &[TextureFormat::R8Unorm][..]),
            (half, &[TextureFormat::R8Unorm][..]),
            (half, &[TextureFormat::R8Unorm][..]),
        ],
        VideoFormat::P010 => vec![
            (
                size,
                &[TextureFormat::Rg8Unorm, TextureFormat::R16Unorm][..],
            ),
            (
                half,
                &[TextureFormat::Rgba8Unorm, TextureFormat::Rg16Unorm][..],
            ),
        ],
    }
}

/// Shader mode for one plane, from format + plane index + the
/// texture format actually supplied (see `shader/planar.slang`).
pub const fn planar_plane_mode(
    format: VideoFormat,
    index: usize,
    texture_format: TextureFormat,
) -> u32 {
    match (format, index) {
        (VideoFormat::Nv12 | VideoFormat::Yuv420p, 0) => 0,
        (VideoFormat::Nv12, _) => 1,
        (VideoFormat::Yuv420p, 1) => 2,
        (VideoFormat::Yuv420p, _) => 3,
        (VideoFormat::P010, 0) => match texture_format {
            TextureFormat::R16Unorm => 6,
            _ => 4,
        },
        (VideoFormat::P010, _) => match texture_format {
            TextureFormat::Rg16Unorm => 7,
            _ => 5,
        },
    }
}
