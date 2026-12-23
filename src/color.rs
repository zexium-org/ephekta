//! Color metadata. Texture color space travels as a type-level value;
//! conversion happens only through explicit functions, never implicitly.

/// Color primaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Primaries {
    Bt601,
    Bt709,
    Bt2020,
    Srgb,
}

/// Transfer function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Transfer {
    Linear,
    Bt709,
    Srgb,
    Pq,
    Hlg,
}

/// Signal range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Range {
    Limited,
    Full,
}

/// YCbCr matrix. Unused for RGB input (`Identity`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Matrix {
    Bt601,
    Bt709,
    Bt2020Ncl,
    Identity,
}

/// Color metadata of a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ColorMeta {
    pub primaries: Primaries,
    pub transfer: Transfer,
    pub range: Range,
    pub matrix: Matrix,
}

impl ColorMeta {
    #[must_use]
    pub const fn bt601_limited() -> Self {
        Self {
            primaries: Primaries::Bt601,
            transfer: Transfer::Bt709,
            range: Range::Limited,
            matrix: Matrix::Bt601,
        }
    }

    #[must_use]
    pub const fn bt709_limited() -> Self {
        Self {
            primaries: Primaries::Bt709,
            transfer: Transfer::Bt709,
            range: Range::Limited,
            matrix: Matrix::Bt709,
        }
    }

    #[must_use]
    pub const fn bt2020_pq_limited() -> Self {
        Self {
            primaries: Primaries::Bt2020,
            transfer: Transfer::Pq,
            range: Range::Limited,
            matrix: Matrix::Bt2020Ncl,
        }
    }

    #[must_use]
    pub const fn srgb_full() -> Self {
        Self {
            primaries: Primaries::Srgb,
            transfer: Transfer::Srgb,
            range: Range::Full,
            matrix: Matrix::Identity,
        }
    }

    /// Linear working space (BT.709 primaries, linear, full range).
    #[must_use]
    pub const fn linear709() -> Self {
        Self {
            primaries: Primaries::Bt709,
            transfer: Transfer::Linear,
            range: Range::Full,
            matrix: Matrix::Identity,
        }
    }
}

/// Working space. All compositing happens here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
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
            },
        }
    }
}

/// Output target: final tone mapping / conversion destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Output {
    #[default]
    SdrSrgb,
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
            Self::HdrPq => ColorMeta::bt2020_pq_limited(),
            Self::HdrHlg => ColorMeta {
                primaries: Primaries::Bt2020,
                transfer: Transfer::Hlg,
                range: Range::Limited,
                matrix: Matrix::Bt2020Ncl,
            },
            Self::Linear => working.meta(),
        }
    }
}

/// Tone mapping operator applied before SDR/HDR encoding.
/// Ignored for [`Output::Linear`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ToneMap {
    /// ACES fitted (Stephen Hill).
    #[default]
    Aces,
    /// `AgX` approximation (sigmoid on log2 exposure).
    AgX,
    /// No tone mapping; values are clamped at encode time.
    None,
}
