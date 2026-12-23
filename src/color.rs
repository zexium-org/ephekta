//! 色メタデータ。入力テクスチャの色空間を型で運ぶ。
//! 変換は明示関数だけが行い、暗黙変換はしない。

/// 色域 (primaries)。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Primaries {
    Bt601,
    Bt709,
    Bt2020,
    Srgb,
}

/// 伝達関数。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Transfer {
    Linear,
    Bt709,
    Srgb,
    Pq,
    Hlg,
}

/// 信号レンジ。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Range {
    Limited,
    Full,
}

/// YCbCr マトリクス。RGB 入力では `None` 相当として使わない。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Matrix {
    Bt601,
    Bt709,
    Bt2020Ncl,
    Identity,
}

/// テクスチャの色メタデータ。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ColorMeta {
    pub primaries: Primaries,
    pub transfer: Transfer,
    pub range: Range,
    pub matrix: Matrix,
}

impl ColorMeta {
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

    /// 合成用リニア作業空間 (BT.709 primaries, linear, full)。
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

/// 作業空間。合成計算は全てここで行う。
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

/// 出力先。最終段のトーンマッピング/変換先 (Phase 1)。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Output {
    #[default]
    SdrSrgb,
    HdrPq,
    HdrHlg,
    /// 変換せずリニアのまま出す (中間出力・検証用)。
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
