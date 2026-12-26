//! CPU reference implementation of the Phase 1 color pipeline.
//!
//! The GPU shaders mirror these formulas; pixel tests compare GPU output
//! against this module. Tolerance for `Rgba16Float` storage is about
//! `2e-3` absolute in linear space.

use crate::{ChromaSiting, ColorMeta, Matrix, Primaries, Range, ToneMap, Transfer, WorkingSpace};

mod geometry;
mod output;
#[cfg(test)]
mod tests;

pub use geometry::{layer_source_pos, oit_resolve, sd_rounded_rect};
pub use output::{blend, encode, tone_map};

const fn kr_kb(matrix: Matrix) -> (f32, f32) {
    match matrix {
        Matrix::Bt601 => (0.299, 0.114),
        Matrix::Bt709 | Matrix::Identity => (0.2126, 0.0722),
        Matrix::Bt2020Ncl => (0.2627, 0.0593),
    }
}

/// Normalized YCbCr (code ratios in `[0, 1]`) to nonlinear RGB.
#[must_use]
pub fn ycbcr_to_rgb(yuv: [f32; 3], meta: ColorMeta, bits: u32) -> [f32; 3] {
    let (y, cb, cr) = match meta.range {
        Range::Limited => {
            let (scale, shift) = if bits >= 10 {
                (1023.0, 4.0)
            } else {
                (255.0, 1.0)
            };
            (
                16.0f32.mul_add(-shift, yuv[0] * scale) / (219.0 * shift),
                128.0f32.mul_add(-shift, yuv[1] * scale) / (224.0 * shift),
                128.0f32.mul_add(-shift, yuv[2] * scale) / (224.0 * shift),
            )
        }
        Range::Full => (yuv[0], yuv[1] - 0.5, yuv[2] - 0.5),
    };
    let (kr, kb) = kr_kb(meta.matrix);
    let kg = 1.0 - kr - kb;
    let r = f32::mul_add(2.0 * (1.0 - kr), cr, y);
    let b = f32::mul_add(2.0 * (1.0 - kb), cb, y);
    let g = f32::mul_add(kb, -b, f32::mul_add(kr, -r, y)) / kg;
    [r, g, b]
}

/// Nonlinear to linear per transfer function. PQ output has
/// 10000 nits = 1.0; HLG output is scene-linear `[0, 1]`.
#[must_use]
pub fn to_linear(rgb: [f32; 3], transfer: Transfer) -> [f32; 3] {
    rgb.map(|v| match transfer {
        Transfer::Linear => v,
        Transfer::Bt709 => {
            if v < 0.081 {
                v / 4.5
            } else {
                ((v + 0.099) / 1.099).max(0.0).powf(1.0 / 0.45)
            }
        }
        Transfer::Srgb => {
            if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).max(0.0).powf(2.4)
            }
        }
        Transfer::Pq => {
            let (m1, m2) = (0.159_301_76_f32, 78.843_75_f32);
            let (c1, c2, c3) = (0.835_937_5_f32, 18.851_563_f32, 18.6875_f32);
            let p = v.max(0.0).powf(1.0 / m2);
            ((p - c1).max(0.0) / f32::mul_add(c3, -p, c2)).powf(1.0 / m1)
        }
        Transfer::Hlg => {
            let (a, b, c) = (0.178_832_77_f32, 0.284_668_92_f32, 0.559_910_7_f32);
            if v <= 0.5 {
                v * v / 3.0
            } else {
                (((v - c) / a).exp() + b) / 12.0
            }
        }
    })
}

pub(super) fn mul(m: [[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    m.map(|row| f32::mul_add(row[2], v[2], f32::mul_add(row[1], v[1], row[0] * v[0])))
}

/// Linear primaries conversion. BT.601 uses the SMPTE-C approximation
/// commonly used for SD content; sRGB shares BT.709 primaries.
#[must_use]
pub fn convert_primaries(rgb: [f32; 3], from: Primaries, working: WorkingSpace) -> [f32; 3] {
    let to2020 = matches!(working, WorkingSpace::Linear2020);
    match (from, to2020) {
        (Primaries::Bt709 | Primaries::Srgb, false) | (Primaries::Bt2020, true) => rgb,
        (Primaries::Bt2020, false) => mul(
            [
                [1.6605, -0.5876, -0.0728],
                [-0.1246, 1.1329, -0.0083],
                [-0.0182, -0.1006, 1.1187],
            ],
            rgb,
        ),
        (Primaries::Bt709 | Primaries::Srgb, true) => mul(
            [
                [0.6274, 0.3293, 0.0433],
                [0.0691, 0.9195, 0.0114],
                [0.0164, 0.0880, 0.8956],
            ],
            rgb,
        ),
        (Primaries::Bt601, false) => mul(
            [
                [0.9397, 0.0502, 0.0101],
                [0.0178, 0.9658, 0.0164],
                [-0.0016, -0.0044, 1.0060],
            ],
            rgb,
        ),
        (Primaries::Bt601, true) => convert_primaries(
            convert_primaries(rgb, Primaries::Bt601, WorkingSpace::Linear709),
            Primaries::Bt709,
            WorkingSpace::Linear2020,
        ),
    }
}

/// Linear to nonlinear per transfer function (inverse of
/// [`to_linear`]). PQ expects working-space scale (1.0 = 1000 nits),
/// HLG scene-linear `[0, 1]`, matching [`encode`].
#[must_use]
pub fn from_linear(rgb: [f32; 3], transfer: Transfer) -> [f32; 3] {
    rgb.map(|v| match transfer {
        Transfer::Linear => v,
        Transfer::Bt709 => {
            if v < 0.018 {
                v * 4.5
            } else {
                1.099f32.mul_add(v.max(0.0).powf(0.45), -0.099)
            }
        }
        Transfer::Srgb => {
            if v <= 0.003_130_8 {
                v * 12.92
            } else {
                1.055f32.mul_add(v.max(0.0).powf(1.0 / 2.4), -0.055)
            }
        }
        Transfer::Pq => {
            let y = (v.max(0.0) * 0.1).powf(0.159_301_76);
            (18.851_563f32.mul_add(y, 0.835_937_5) / 18.6875f32.mul_add(y, 1.0)).powf(78.843_75)
        }
        Transfer::Hlg => {
            let (a, b, c) = (0.178_832_77_f32, 0.284_668_92_f32, 0.559_910_7_f32);
            if v <= 1.0 / 12.0 {
                (3.0 * v.max(0.0)).sqrt()
            } else {
                a.mul_add(12.0f32.mul_add(v, -b).ln(), c)
            }
        }
    })
}

/// Linear RGB in `primaries` from linear working-space RGB (inverse
/// of [`convert_primaries`]).
#[must_use]
pub fn primaries_from_working(
    rgb: [f32; 3],
    working: WorkingSpace,
    primaries: Primaries,
) -> [f32; 3] {
    let from2020 = matches!(working, WorkingSpace::Linear2020);
    match (primaries, from2020) {
        (Primaries::Bt709 | Primaries::Srgb, false) | (Primaries::Bt2020, true) => rgb,
        (Primaries::Bt2020, false) => mul(
            [
                [0.6274, 0.3293, 0.0433],
                [0.0691, 0.9195, 0.0114],
                [0.0164, 0.0880, 0.8956],
            ],
            rgb,
        ),
        (Primaries::Bt709 | Primaries::Srgb, true) => mul(
            [
                [1.6605, -0.5876, -0.0728],
                [-0.1246, 1.1329, -0.0083],
                [-0.0182, -0.1006, 1.1187],
            ],
            rgb,
        ),
        (Primaries::Bt601, _) => {
            let rgb709 = if from2020 {
                primaries_from_working(rgb, working, Primaries::Bt709)
            } else {
                rgb
            };
            // Inverse of the SMPTE-C approximation in convert_primaries.
            mul(
                [
                    [1.0652, -0.0554, -0.0098],
                    [-0.0197, 1.0364, -0.0167],
                    [0.0016, 0.0044, 0.9939],
                ],
                rgb709,
            )
        }
    }
}

/// Nonlinear RGB to normalized YCbCr code ratios in `[0, 1]`
/// (inverse of [`ycbcr_to_rgb`]). Input is clamped to `[0, 1]` per
/// channel first, as the planar output pass does.
#[must_use]
pub fn rgb_to_ycbcr(rgb: [f32; 3], meta: ColorMeta, bits: u32) -> [f32; 3] {
    let [r, g, b] = rgb.map(|v| v.clamp(0.0, 1.0));
    let (kr, kb) = kr_kb(meta.matrix);
    let kg = 1.0 - kr - kb;
    let y = kr.mul_add(r, kg.mul_add(g, kb * b));
    let cb = (b - y) / (2.0 * (1.0 - kb));
    let cr = (r - y) / (2.0 * (1.0 - kr));
    match meta.range {
        Range::Full => [y, cb + 0.5, cr + 0.5].map(|v| v.clamp(0.0, 1.0)),
        Range::Limited => {
            let (scale, shift) = if bits >= 10 {
                (1023.0, 4.0)
            } else {
                (255.0, 1.0)
            };
            [
                219.0f32.mul_add(shift * y, 16.0 * shift) / scale,
                224.0f32.mul_add(shift * cb, 128.0 * shift) / scale,
                224.0f32.mul_add(shift * cr, 128.0 * shift) / scale,
            ]
            .map(|v| v.clamp(0.0, 1.0))
        }
    }
}

/// Full planar output conversion of one pixel.
///
/// Linear working-space RGB to YCbCr code ratios, with tone
/// mapping. [`ToneMap::Auto`] resolves to ACES for SDR transfers
/// (BT.709 / sRGB) and none for PQ / HLG, mirroring [`Output`](crate::Output)
/// resolution.
#[must_use]
pub fn working_to_ycbcr(
    rgb: [f32; 3],
    working: WorkingSpace,
    meta: ColorMeta,
    bits: u32,
    op: ToneMap,
) -> [f32; 3] {
    let op = match (op, meta.transfer) {
        (ToneMap::Auto, Transfer::Bt709 | Transfer::Srgb) => ToneMap::Aces,
        (ToneMap::Auto, _) => ToneMap::None,
        (explicit, _) => explicit,
    };
    let mapped = tone_map(primaries_from_working(rgb, working, meta.primaries), op);
    rgb_to_ycbcr(from_linear(mapped, meta.transfer), meta, bits)
}

/// One 4:2:0 chroma sample from full-resolution YCbCr code ratios.
///
/// Bilinear interpolation of the chroma channels at the sited
/// center of `block` — the same kernel the composite pass uses to
/// upsample, so the round trip is consistent. `pixels` is
/// row-major `size` texels of [`working_to_ycbcr`] output.
#[must_use]
#[expect(clippy::cast_precision_loss)]
pub fn downsample_chroma(
    pixels: &[[f32; 3]],
    size: [u32; 2],
    block: [u32; 2],
    siting: ChromaSiting,
) -> [f32; 2] {
    let offset = siting.offset();
    let pos = [
        (block[0] as f32).mul_add(2.0, offset[0]),
        (block[1] as f32).mul_add(2.0, offset[1]),
    ];
    let channel = |index: usize| {
        let plane: Vec<f32> = pixels
            .iter()
            .map(|px| px.get(index).copied().unwrap_or(0.0))
            .collect();
        sample_bilinear_plane(&plane, size, pos)
    };
    [channel(1), channel(2)]
}

/// Full input conversion: YCbCr code ratios to linear working-space RGB.
#[must_use]
pub fn yuv_to_working(
    yuv: [f32; 3],
    meta: ColorMeta,
    bits: u32,
    working: WorkingSpace,
) -> [f32; 3] {
    let rgb = ycbcr_to_rgb(yuv, meta, bits);
    convert_primaries(to_linear(rgb, meta.transfer), meta.primaries, working)
}

/// Chroma-plane position for a luma-space position under 4:2:0
/// `siting`.
///
/// Chroma texel `i` is centered at luma
/// `2i + siting.offset()`; the returned position uses the same
/// convention as luma positions (texel centers at half-integers),
/// so it feeds [`sample_bilinear_plane`] directly. Mirrors the
/// composite shader's `chroma_pos`.
#[must_use]
pub fn chroma_sample_pos(src_pos: [f32; 2], siting: ChromaSiting) -> [f32; 2] {
    let offset = siting.offset();
    [
        (src_pos[0] - offset[0]).mul_add(0.5, 0.5),
        (src_pos[1] - offset[1]).mul_add(0.5, 0.5),
    ]
}

/// Bilinear sample of a single-channel plane (row-major, `size`
/// texels) at `pos`, texel centers at half-integers, clamped at
/// the edges. Mirrors the composite shader's `sample_bilinear`.
#[must_use]
#[expect(clippy::cast_possible_truncation)]
pub fn sample_bilinear_plane(plane: &[f32], size: [u32; 2], pos: [f32; 2]) -> f32 {
    let load = |x: i32, y: i32| {
        let max = size.map(|v| i32::try_from(v).unwrap_or(i32::MAX) - 1);
        let cx = usize::try_from(x.clamp(0, max[0])).unwrap_or(0);
        let cy = usize::try_from(y.clamp(0, max[1])).unwrap_or(0);
        let stride = usize::try_from(size[0]).unwrap_or(0);
        plane.get(cy * stride + cx).copied().unwrap_or(0.0)
    };
    let base = [(pos[0] - 0.5).floor() + 0.5, (pos[1] - 0.5).floor() + 0.5];
    let frac = [pos[0] - base[0], pos[1] - base[1]];
    let p = [(base[0] - 0.5) as i32, (base[1] - 0.5) as i32];
    let top = load(p[0], p[1]).mul_add(1.0 - frac[0], load(p[0] + 1, p[1]) * frac[0]);
    let bottom = load(p[0], p[1] + 1).mul_add(1.0 - frac[0], load(p[0] + 1, p[1] + 1) * frac[0]);
    top.mul_add(1.0 - frac[1], bottom * frac[1])
}

/// RGB input conversion to linear working-space RGB.
#[must_use]
pub fn rgb_to_working(rgb: [f32; 3], meta: ColorMeta, working: WorkingSpace) -> [f32; 3] {
    convert_primaries(to_linear(rgb, meta.transfer), meta.primaries, working)
}
