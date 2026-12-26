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

/// Color metadata of a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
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
            (Self::Auto, Output::SdrSrgb) => Self::Aces,
            (Self::Auto, _) => Self::None,
            (explicit, _) => explicit,
        }
    }
}
