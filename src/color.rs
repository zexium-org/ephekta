//! Color metadata. Texture color space travels as a type-level value;
//! conversion happens only through explicit functions, never implicitly.

/// Color primaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Primaries {
    Bt601,
    Bt709,
    Bt2020,
    Srgb,
}

/// Transfer function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Transfer {
    Linear,
    Bt709,
    Srgb,
    Pq,
    Hlg,
}

/// Signal range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Range {
    Limited,
    Full,
}

/// YCbCr matrix. Unused for RGB input (`Identity`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Matrix {
    Bt601,
    Bt709,
    Bt2020Ncl,
    Identity,
}

/// Chroma sample position within each 2x2 luma block of a 4:2:0
/// signal (H.273 `chroma_sample_loc_type` 0-5, in declaration
/// order). Irrelevant for RGB and 4:4:4 input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum ChromaSiting {
    /// Horizontally co-sited with the left luma column, vertically
    /// centered (MPEG-2 / BT.601 / BT.709).
    #[default]
    Left,
    /// Centered horizontally and vertically (JPEG / MPEG-1).
    Center,
    /// Co-sited with the top-left luma sample (HEVC / BT.2020).
    TopLeft,
    /// Centered horizontally, co-sited with the top luma row.
    Top,
    /// Co-sited with the left column, vertically on the bottom row.
    BottomLeft,
    /// Centered horizontally, co-sited with the bottom luma row.
    Bottom,
}

impl ChromaSiting {
    /// Offset of the chroma sample center from the top-left corner
    /// of its 2x2 luma block, in luma pixels. Luma sample centers
    /// sit at half-integer coordinates, so `Left` is `(0.5, 1.0)`.
    #[must_use]
    pub const fn offset(self) -> [f32; 2] {
        match self {
            Self::Left => [0.5, 1.0],
            Self::Center => [1.0, 1.0],
            Self::TopLeft => [0.5, 0.5],
            Self::Top => [1.0, 0.5],
            Self::BottomLeft => [0.5, 1.5],
            Self::Bottom => [1.0, 1.5],
        }
    }
}

/// Mastering display color volume (SMPTE ST 2086): CIE 1931 xy
/// chromaticities of the mastering primaries and white point, and
/// the mastering luminance range in cd/m^2 (nits).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct MasteringDisplay {
    /// R, G, B primary chromaticities.
    pub primaries: [[f32; 2]; 3],
    pub white_point: [f32; 2],
    pub max_luminance: f32,
    pub min_luminance: f32,
}

impl MasteringDisplay {
    /// BT.2020 primaries, D65 white.
    #[must_use]
    pub const fn bt2020_d65(max_luminance: f32, min_luminance: f32) -> Self {
        Self {
            primaries: [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]],
            white_point: [0.3127, 0.3290],
            max_luminance,
            min_luminance,
        }
    }

    /// DCI-P3 primaries, D65 white (the common HDR mastering volume).
    #[must_use]
    pub const fn dci_p3_d65(max_luminance: f32, min_luminance: f32) -> Self {
        Self {
            primaries: [[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]],
            white_point: [0.3127, 0.3290],
            max_luminance,
            min_luminance,
        }
    }

    #[must_use]
    pub const fn with_primaries(mut self, primaries: [[f32; 2]; 3]) -> Self {
        self.primaries = primaries;
        self
    }

    #[must_use]
    pub const fn with_white_point(mut self, white_point: [f32; 2]) -> Self {
        self.white_point = white_point;
        self
    }

    #[must_use]
    pub const fn with_luminance_range(mut self, max_luminance: f32, min_luminance: f32) -> Self {
        self.max_luminance = max_luminance;
        self.min_luminance = min_luminance;
        self
    }
}

/// Static HDR metadata (ST 2086 mastering volume plus CTA-861
/// `MaxCLL` / `MaxFALL`, in cd/m^2). Every field is optional:
/// absent means unknown, not zero.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub struct HdrMetadata {
    pub mastering: Option<MasteringDisplay>,
    /// Maximum content light level.
    pub max_cll: Option<f32>,
    /// Maximum frame-average light level.
    pub max_fall: Option<f32>,
}

impl HdrMetadata {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            mastering: None,
            max_cll: None,
            max_fall: None,
        }
    }

    #[must_use]
    pub const fn with_mastering(mut self, mastering: MasteringDisplay) -> Self {
        self.mastering = Some(mastering);
        self
    }

    #[must_use]
    pub const fn with_max_cll(mut self, max_cll: f32) -> Self {
        self.max_cll = Some(max_cll);
        self
    }

    #[must_use]
    pub const fn with_max_fall(mut self, max_fall: f32) -> Self {
        self.max_fall = Some(max_fall);
        self
    }

    /// Whether no field is set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.mastering.is_none() && self.max_cll.is_none() && self.max_fall.is_none()
    }
}

/// Color metadata of a texture.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ColorMeta {
    pub primaries: Primaries,
    pub transfer: Transfer,
    pub range: Range,
    pub matrix: Matrix,
    /// 4:2:0 chroma position; see [`ChromaSiting`].
    pub chroma_siting: ChromaSiting,
    /// Static HDR metadata, when known.
    pub hdr: Option<HdrMetadata>,
}

impl ColorMeta {
    #[must_use]
    pub const fn bt601_limited() -> Self {
        Self {
            primaries: Primaries::Bt601,
            transfer: Transfer::Bt709,
            range: Range::Limited,
            matrix: Matrix::Bt601,
            chroma_siting: ChromaSiting::Left,
            hdr: None,
        }
    }

    #[must_use]
    pub const fn bt709_limited() -> Self {
        Self {
            primaries: Primaries::Bt709,
            transfer: Transfer::Bt709,
            range: Range::Limited,
            matrix: Matrix::Bt709,
            chroma_siting: ChromaSiting::Left,
            hdr: None,
        }
    }

    #[must_use]
    pub const fn bt2020_pq_limited() -> Self {
        Self {
            primaries: Primaries::Bt2020,
            transfer: Transfer::Pq,
            range: Range::Limited,
            matrix: Matrix::Bt2020Ncl,
            chroma_siting: ChromaSiting::TopLeft,
            hdr: None,
        }
    }

    /// Full-range BT.2020 RGB with PQ transfer, as written by the HDR
    /// output pass. Unlike [`Self::bt2020_pq_limited`] (a YCbCr video
    /// signal), this describes RGB texels, so the matrix is `Identity`.
    #[must_use]
    pub const fn bt2020_pq_full() -> Self {
        Self {
            primaries: Primaries::Bt2020,
            transfer: Transfer::Pq,
            range: Range::Full,
            matrix: Matrix::Identity,
            chroma_siting: ChromaSiting::Center,
            hdr: None,
        }
    }

    /// Full-range BT.2020 RGB with HLG transfer, as written by the HDR
    /// output pass.
    #[must_use]
    pub const fn bt2020_hlg_full() -> Self {
        Self {
            primaries: Primaries::Bt2020,
            transfer: Transfer::Hlg,
            range: Range::Full,
            matrix: Matrix::Identity,
            chroma_siting: ChromaSiting::Center,
            hdr: None,
        }
    }

    /// Full-range BT.709 RGB (BT.709 primaries and transfer), as
    /// written by the SDR output pass. RGB texels, so `Identity`.
    #[must_use]
    pub const fn bt709_rgb_full() -> Self {
        Self {
            primaries: Primaries::Bt709,
            transfer: Transfer::Bt709,
            range: Range::Full,
            matrix: Matrix::Identity,
            chroma_siting: ChromaSiting::Center,
            hdr: None,
        }
    }

    /// Limited-range BT.709 RGB: code values occupy 16..=235 of the
    /// 8-bit range (scaled proportionally at other depths), as
    /// written by the SDR output pass. Unlike
    /// [`Self::bt709_limited`] (a YCbCr video signal), this
    /// describes RGB texels, so the matrix is `Identity`.
    #[must_use]
    pub const fn bt709_rgb_limited() -> Self {
        Self {
            primaries: Primaries::Bt709,
            transfer: Transfer::Bt709,
            range: Range::Limited,
            matrix: Matrix::Identity,
            chroma_siting: ChromaSiting::Center,
            hdr: None,
        }
    }

    /// Limited-range sRGB RGB (16..=235 of 8-bit), as written by
    /// the SDR output pass.
    #[must_use]
    pub const fn srgb_limited() -> Self {
        Self {
            primaries: Primaries::Srgb,
            transfer: Transfer::Srgb,
            range: Range::Limited,
            matrix: Matrix::Identity,
            chroma_siting: ChromaSiting::Center,
            hdr: None,
        }
    }

    #[must_use]
    pub const fn srgb_full() -> Self {
        Self {
            primaries: Primaries::Srgb,
            transfer: Transfer::Srgb,
            range: Range::Full,
            matrix: Matrix::Identity,
            chroma_siting: ChromaSiting::Center,
            hdr: None,
        }
    }

    /// Copy with different primaries. Start from a preset and adjust
    /// with the `with_*` methods; struct literals are not part of the
    /// API, so fields can be added without breaking construction.
    #[must_use]
    pub const fn with_primaries(mut self, primaries: Primaries) -> Self {
        self.primaries = primaries;
        self
    }

    #[must_use]
    pub const fn with_transfer(mut self, transfer: Transfer) -> Self {
        self.transfer = transfer;
        self
    }

    #[must_use]
    pub const fn with_range(mut self, range: Range) -> Self {
        self.range = range;
        self
    }

    #[must_use]
    pub const fn with_matrix(mut self, matrix: Matrix) -> Self {
        self.matrix = matrix;
        self
    }

    #[must_use]
    pub const fn with_chroma_siting(mut self, chroma_siting: ChromaSiting) -> Self {
        self.chroma_siting = chroma_siting;
        self
    }

    #[must_use]
    pub const fn with_hdr(mut self, hdr: Option<HdrMetadata>) -> Self {
        self.hdr = hdr;
        self
    }

    /// Linear working space (BT.709 primaries, linear, full range).
    #[must_use]
    pub const fn linear709() -> Self {
        Self {
            primaries: Primaries::Bt709,
            transfer: Transfer::Linear,
            range: Range::Full,
            matrix: Matrix::Identity,
            chroma_siting: ChromaSiting::Center,
            hdr: None,
        }
    }
}

/// Working space. All compositing happens here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum WorkingSpace {
    #[default]
    Linear709,
    Linear2020,
}

impl WorkingSpace {
    #[must_use]
    pub const fn meta(self) -> ColorMeta {
        match self {
            Self::Linear709 => ColorMeta::linear709(),
            Self::Linear2020 => ColorMeta {
                primaries: Primaries::Bt2020,
                transfer: Transfer::Linear,
                range: Range::Full,
                matrix: Matrix::Identity,
                chroma_siting: ChromaSiting::Center,
                hdr: None,
            },
        }
    }
}

/// Output target: final tone mapping / conversion destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum Output {
    #[default]
    SdrSrgb,
    /// SDR with BT.709 primaries and transfer, full-range RGB.
    /// The broadcast SDR encoding, distinct from sRGB transfer.
    SdrBt709,
    /// sRGB transfer in limited-range RGB (16..=235 of 8-bit),
    /// for receivers that expect a limited-range signal. Alpha
    /// stays full-range.
    SdrSrgbLimited,
    /// BT.709 transfer in limited-range RGB (16..=235 of 8-bit).
    /// Alpha stays full-range.
    SdrBt709Limited,
    HdrPq,
    HdrHlg,
    /// No conversion; linear working space as-is (intermediate / verification).
    Linear,
}

impl Output {
    #[must_use]
    pub const fn meta(self, working: WorkingSpace) -> ColorMeta {
        match self {
            Self::SdrSrgb => ColorMeta::srgb_full(),
            Self::SdrBt709 => ColorMeta::bt709_rgb_full(),
            Self::SdrSrgbLimited => ColorMeta::srgb_limited(),
            Self::SdrBt709Limited => ColorMeta::bt709_rgb_limited(),
            // The output pass writes full-range RGB texels, not a
            // limited-range YCbCr signal; the metadata must say so.
            Self::HdrPq => ColorMeta::bt2020_pq_full(),
            Self::HdrHlg => ColorMeta::bt2020_hlg_full(),
            Self::Linear => working.meta(),
        }
    }
}

/// Tone mapping operator applied before SDR/HDR encoding.
/// Ignored for [`Output::Linear`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum ToneMap {
    /// Chosen from the output: ACES for SDR, none for HDR/Linear.
    /// HDR outputs carry scene values, so a filmic curve is not
    /// applied unless explicitly requested.
    #[default]
    Auto,
    /// ACES fitted (Stephen Hill).
    Aces,
    /// `AgX` approximation (sigmoid on log2 exposure).
    AgX,
    /// No tone mapping; values are clamped at encode time.
    None,
}

impl ToneMap {
    /// Resolve [`Self::Auto`] against an output target. Explicit
    /// operators pass through unchanged.
    #[must_use]
    pub const fn resolve(self, output: Output) -> Self {
        match (self, output) {
            (
                Self::Auto,
                Output::SdrSrgb
                | Output::SdrBt709
                | Output::SdrSrgbLimited
                | Output::SdrBt709Limited,
            ) => Self::Aces,
            (Self::Auto, _) => Self::None,
            (explicit, _) => explicit,
        }
    }
}
