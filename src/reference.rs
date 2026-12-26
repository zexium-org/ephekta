//! CPU reference implementation of the Phase 1 color pipeline.
//!
//! The GPU shaders mirror these formulas; pixel tests compare GPU output
//! against this module. Tolerance for `Rgba16Float` storage is about
//! `2e-3` absolute in linear space.

use crate::{
    Blend, ChromaSiting, ColorMeta, CropRect, Matrix, Output, Primaries, Range, ToneMap, Transfer,
    Transform, WorkingSpace,
};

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

fn mul(m: [[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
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
/// (BT.709 / sRGB) and none for PQ / HLG, mirroring [`Output`]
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

/// Blend `src` over `dst` in linear space. Both are straight (non-premultiplied)
/// RGBA; `opacity` scales the source alpha first.
#[must_use]
pub fn blend(dst: [f32; 4], src: [f32; 4], mode: Blend, opacity: f32) -> [f32; 4] {
    let a = (src[3] * opacity).clamp(0.0, 1.0);
    match mode {
        Blend::AlphaMask => return [dst[0], dst[1], dst[2], dst[3] * a],
        Blend::LumaMask => {
            let luma = 0.0722f32.mul_add(src[2], 0.7152f32.mul_add(src[1], 0.2126 * src[0]));
            return [
                dst[0],
                dst[1],
                dst[2],
                dst[3] * (luma * opacity).clamp(0.0, 1.0),
            ];
        }
        _ => {}
    }
    let f = |d: f32, s: f32| match mode {
        Blend::Normal | Blend::AlphaMask | Blend::LumaMask => s,
        Blend::Add => d + s,
        Blend::Screen => (1.0 - d).mul_add(-(1.0 - s), 1.0),
        Blend::Multiply => d * s,
        Blend::Overlay => {
            if d < 0.5 {
                2.0 * d * s
            } else {
                (2.0 * (1.0 - d)).mul_add(-(1.0 - s), 1.0)
            }
        }
        Blend::Lighten => d.max(s),
        Blend::Darken => d.min(s),
    };
    let out_a = dst[3].mul_add(1.0 - a, a);
    let [dr, dg, db, _] = dst;
    let [sr, sg, sb, _] = src;
    [
        dr.mul_add(1.0 - a, f(dr, sr) * a),
        dg.mul_add(1.0 - a, f(dg, sg) * a),
        db.mul_add(1.0 - a, f(db, sb) * a),
        out_a,
    ]
}

/// Tone map linear RGB. Input 1.0 is diffuse white.
/// [`ToneMap::Auto`] has no output to resolve against here and acts
/// as [`ToneMap::None`]; [`encode`] resolves it first.
#[must_use]
pub fn tone_map(rgb: [f32; 3], op: ToneMap) -> [f32; 3] {
    match op {
        ToneMap::Auto | ToneMap::None => rgb,
        ToneMap::Aces => {
            // ACES fitted (Stephen Hill): input/output matrices + RRT/ODT fit.
            let x = mul(
                [
                    [0.59719, 0.35458, 0.04823],
                    [0.07600, 0.90834, 0.01566],
                    [0.02840, 0.13383, 0.83777],
                ],
                rgb,
            );
            let y = x.map(|v| {
                let v = v.max(0.0);
                f32::mul_add(v, v + 0.024_578_6, -0.000_090_537)
                    / f32::mul_add(v, 0.983_729f32.mul_add(v, 0.432_951), 0.238_081)
            });
            mul(
                [
                    [1.60475, -0.53108, -0.07367],
                    [-0.10208, 1.10813, -0.00605],
                    [-0.00327, -0.07276, 1.07602],
                ],
                y,
            )
        }
        ToneMap::AgX => {
            // AgX approximation: inset matrix, log2 sigmoid, outset matrix.
            let x = mul(
                [
                    [0.842_479_06, 0.078_433_6, 0.079_223_75],
                    [0.042_328_24, 0.878_468_64, 0.079_166_99],
                    [0.042_375_65, 0.078_433_6, 0.879_143],
                ],
                rgb,
            );
            let y = x.map(|v| {
                let t =
                    ((v.max(1e-10).log2() + 12.473_93) / (4.026_069 - -12.473_93)).clamp(0.0, 1.0);
                let t2 = t * t;
                let t4 = t2 * t2;
                0.1191f32.mul_add(
                    t,
                    0.4298f32.mul_add(
                        t2,
                        f32::mul_add(
                            6.868 * t2,
                            -t,
                            31.96f32.mul_add(t4, f32::mul_add(40.14 * t4, -t, 15.5 * t4 * t2)),
                        ),
                    ),
                ) - 0.00232
            });
            mul(
                [
                    [1.196_879, -0.098_020_88, -0.099_029_74],
                    [-0.052_896_85, 1.151_904, -0.098_961_18],
                    [-0.052_971_635, -0.098_020_88, 1.151_992],
                ],
                y,
            )
        }
    }
}

/// Encode linear working-space RGB to the output. Working-space 1.0 maps
/// to 1000 nits for PQ; HLG treats it as scene white.
#[must_use]
pub fn encode(rgb: [f32; 3], working: WorkingSpace, output: Output, op: ToneMap) -> [f32; 3] {
    let op = op.resolve(output);
    match output {
        Output::Linear => rgb,
        Output::SdrSrgb | Output::SdrBt709 | Output::SdrSrgbLimited | Output::SdrBt709Limited => {
            let mapped = tone_map(
                convert_primaries(rgb, working_primaries(working), WorkingSpace::Linear709),
                op,
            );
            let bt709 = matches!(output, Output::SdrBt709 | Output::SdrBt709Limited);
            let limited = matches!(output, Output::SdrSrgbLimited | Output::SdrBt709Limited);
            mapped.map(|v| {
                let v = v.clamp(0.0, 1.0);
                let encoded = if bt709 {
                    // BT.709 OETF; inverse of the `Transfer::Bt709`
                    // branch in `to_linear`.
                    if v < 0.018 {
                        v * 4.5
                    } else {
                        1.099f32.mul_add(v.powf(0.45), -0.099)
                    }
                } else if v <= 0.003_130_8 {
                    v * 12.92
                } else {
                    1.055f32.mul_add(v.powf(1.0 / 2.4), -0.055)
                };
                if limited {
                    // 16..=235 of the 8-bit range, as a ratio.
                    (219.0f32.mul_add(encoded, 16.0)) / 255.0
                } else {
                    encoded
                }
            })
        }
        Output::HdrPq => {
            let mapped = tone_map(
                convert_primaries(rgb, working_primaries(working), WorkingSpace::Linear2020),
                op,
            );
            mapped.map(|v| {
                // 1.0 = 1000 nits = 0.1 of the PQ range.
                let y = (v.max(0.0) * 0.1).powf(0.159_301_76);
                (18.851_563f32.mul_add(y, 0.835_937_5) / 18.6875f32.mul_add(y, 1.0)).powf(78.843_75)
            })
        }
        Output::HdrHlg => {
            let mapped = tone_map(
                convert_primaries(rgb, working_primaries(working), WorkingSpace::Linear2020),
                op,
            );
            mapped.map(|v| {
                let v = v.max(0.0);
                if v <= 1.0 / 12.0 {
                    (3.0 * v).sqrt()
                } else {
                    0.178_832_77f32.mul_add(12.0f32.mul_add(v, -0.284_668_92).ln(), 0.559_910_7)
                }
            })
        }
    }
}

const fn working_primaries(working: WorkingSpace) -> Primaries {
    match working {
        WorkingSpace::Linear709 => Primaries::Bt709,
        WorkingSpace::Linear2020 => Primaries::Bt2020,
    }
}

/// Source position sampled by one destination pixel center.
///
/// Mirrors the composite shader's placement: natural (cropped) pixel
/// size, `anchor` landing on `translate`, rotation about the anchor,
/// and a negative scale flipping about it. `None` when the
/// destination pixel falls outside the cropped layer.
#[must_use]
#[expect(clippy::cast_precision_loss)]
pub fn layer_source_pos(
    dst_center: [f32; 2],
    transform: Transform,
    src_size: [u32; 2],
) -> Option<[f32; 2]> {
    let crop = transform.crop.unwrap_or(CropRect {
        origin: [0.0, 0.0],
        size: [src_size[0] as f32, src_size[1] as f32],
    });
    let p = [
        dst_center[0] - transform.translate[0],
        dst_center[1] - transform.translate[1],
    ];
    let (sin, cos) = (-transform.rotation).sin_cos();
    let q = [
        transform.anchor[0] + f32::mul_add(sin, -p[1], cos * p[0]) / transform.scale[0],
        transform.anchor[1] + f32::mul_add(cos, p[1], sin * p[0]) / transform.scale[1],
    ];
    if q[0] < 0.0 || q[1] < 0.0 || q[0] >= crop.size[0] || q[1] >= crop.size[1] {
        return None;
    }
    Some([crop.origin[0] + q[0], crop.origin[1] + q[1]])
}

/// Signed distance to a rounded rect (negative inside).
#[must_use]
pub fn sd_rounded_rect(p: [f32; 2], half_size: [f32; 2], radius: f32) -> f32 {
    let q = [
        p[0].abs() - half_size[0] + radius,
        p[1].abs() - half_size[1] + radius,
    ];
    let outside = q[0].max(0.0).hypot(q[1].max(0.0));
    outside + q[0].max(q[1]).min(0.0) - radius
}

/// Weighted-blended OIT resolve of one pixel: `accum` is
/// `sum(color * alpha * weight), sum(alpha * weight)`, `revealage`
/// is `prod(1 - alpha)`. Order-independent by construction.
#[must_use]
pub fn oit_resolve(base: [f32; 4], accum: [f32; 4], revealage: f32) -> [f32; 4] {
    if accum[3] <= 1e-6 {
        return base;
    }
    let avg = [
        accum[0] / accum[3],
        accum[1] / accum[3],
        accum[2] / accum[3],
    ];
    [
        avg[0].mul_add(1.0 - revealage, base[0] * revealage),
        avg[1].mul_add(1.0 - revealage, base[1] * revealage),
        avg[2].mul_add(1.0 - revealage, base[2] * revealage),
        base[3].mul_add(revealage, 1.0 - revealage),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: [f32; 3], b: [f32; 3], tol: f32) {
        for i in 0..3 {
            assert!((a[i] - b[i]).abs() < tol, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn bt709_limited_white_black() {
        let meta = ColorMeta::bt709_limited();
        let white = yuv_to_working(
            [235.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0],
            meta,
            8,
            WorkingSpace::Linear709,
        );
        close(white, [1.0, 1.0, 1.0], 1e-4);
        let black = yuv_to_working(
            [16.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0],
            meta,
            8,
            WorkingSpace::Linear709,
        );
        close(black, [0.0, 0.0, 0.0], 1e-4);
    }

    #[test]
    fn bt709_red_vector() {
        // BT.709 limited red (255,0,0 in nonlinear RGB): Y=63, Cb=102, Cr=240.
        let meta = ColorMeta::bt709_limited();
        let red = yuv_to_working(
            [63.0 / 255.0, 102.0 / 255.0, 240.0 / 255.0],
            meta,
            8,
            WorkingSpace::Linear709,
        );
        close(red, [1.0, 0.0, 0.0], 0.02);
    }

    #[test]
    fn ycbcr_code_values_bt709_limited() {
        let meta = ColorMeta::bt709_limited();
        // Black / white / red nonlinear RGB -> known limited codes.
        let code = |rgb: [f32; 3]| rgb_to_ycbcr(rgb, meta, 8).map(|v| (v * 255.0).round());
        assert_eq!(code([0.0, 0.0, 0.0]), [16.0, 128.0, 128.0]);
        assert_eq!(code([1.0, 1.0, 1.0]), [235.0, 128.0, 128.0]);
        assert_eq!(code([1.0, 0.0, 0.0]), [63.0, 102.0, 240.0]);
        assert_eq!(code([0.0, 0.0, 1.0]), [32.0, 240.0, 118.0]);
        // Full range: black 0, white 255, chroma centered at 0.5.
        let full = meta.with_range(Range::Full);
        assert_eq!(rgb_to_ycbcr([0.0, 0.0, 0.0], full, 8), [0.0, 0.5, 0.5]);
        assert_eq!(rgb_to_ycbcr([1.0, 1.0, 1.0], full, 8), [1.0, 0.5, 0.5]);
        // 10-bit limited: black 64, white 940, neutral chroma 512.
        let code10 = |rgb: [f32; 3]| rgb_to_ycbcr(rgb, meta, 10).map(|v| (v * 1023.0).round());
        assert_eq!(code10([0.0, 0.0, 0.0]), [64.0, 512.0, 512.0]);
        assert_eq!(code10([1.0, 1.0, 1.0]), [940.0, 512.0, 512.0]);
    }

    #[test]
    fn ycbcr_roundtrip_all_matrices_ranges_bits() {
        for meta in [
            ColorMeta::bt601_limited(),
            ColorMeta::bt709_limited(),
            ColorMeta::bt2020_pq_limited(),
            ColorMeta::bt709_limited().with_range(Range::Full),
        ] {
            for bits in [8, 10] {
                for rgb in [[0.2, 0.5, 0.8], [0.9, 0.1, 0.3], [0.5, 0.5, 0.5]] {
                    let back = ycbcr_to_rgb(rgb_to_ycbcr(rgb, meta, bits), meta, bits);
                    close(back, rgb, 1e-5);
                }
            }
        }
    }

    #[test]
    fn working_to_ycbcr_roundtrip_and_auto() {
        // Linear 709 gray through BT.709 limited with no tone map,
        // back through the input conversion.
        let meta = ColorMeta::bt709_limited();
        let ycbcr = working_to_ycbcr(
            [0.25, 0.25, 0.25],
            WorkingSpace::Linear709,
            meta,
            8,
            ToneMap::None,
        );
        let back = yuv_to_working(ycbcr, meta, 8, WorkingSpace::Linear709);
        close(back, [0.25, 0.25, 0.25], 1e-4);
        // Auto = ACES for SDR transfer, none for PQ.
        let rgb = [0.8, 0.4, 0.2];
        assert_eq!(
            working_to_ycbcr(rgb, WorkingSpace::Linear709, meta, 8, ToneMap::Auto),
            working_to_ycbcr(rgb, WorkingSpace::Linear709, meta, 8, ToneMap::Aces)
        );
        let pq = ColorMeta::bt2020_pq_limited();
        assert_eq!(
            working_to_ycbcr(rgb, WorkingSpace::Linear2020, pq, 10, ToneMap::Auto),
            working_to_ycbcr(rgb, WorkingSpace::Linear2020, pq, 10, ToneMap::None)
        );
        // PQ white at working 1.0 (1000 nits): Y10 limited code for
        // PQ signal ~0.7518 is 64 + 876 * 0.7518 = 723.
        let white = working_to_ycbcr(
            [1.0, 1.0, 1.0],
            WorkingSpace::Linear2020,
            pq,
            10,
            ToneMap::None,
        );
        assert!(white[0].mul_add(1023.0, -723.0).abs() < 1.5, "{white:?}");
        assert!(white[1].mul_add(1023.0, -512.0).abs() < 0.5, "{white:?}");
    }

    #[test]
    fn from_linear_inverts_to_linear() {
        for transfer in [Transfer::Bt709, Transfer::Srgb, Transfer::Hlg] {
            for v in [0.0, 0.01, 0.18, 0.5, 1.0] {
                let back = to_linear(from_linear([v, v, v], transfer), transfer);
                close(back, [v, v, v], 1e-5);
            }
        }
        // PQ uses working scale: 1.0 = 1000 nits = 0.1 in to_linear.
        let encoded = from_linear([1.0, 1.0, 1.0], Transfer::Pq);
        close(encoded, [0.7518, 0.7518, 0.7518], 1e-3);
        close(to_linear(encoded, Transfer::Pq), [0.1, 0.1, 0.1], 1e-4);
    }

    #[test]
    fn chroma_downsample_follows_siting() {
        // 2x2 block, chroma ramp: Cb = x, Cr = y (pixel centers).
        let pixels = [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        // TopLeft samples pixel (0,0) exactly; Center averages all
        // four; Left averages the left column.
        assert_eq!(
            downsample_chroma(&pixels, [2, 2], [0, 0], ChromaSiting::TopLeft),
            [0.0, 0.0]
        );
        assert_eq!(
            downsample_chroma(&pixels, [2, 2], [0, 0], ChromaSiting::Center),
            [0.5, 0.5]
        );
        assert_eq!(
            downsample_chroma(&pixels, [2, 2], [0, 0], ChromaSiting::Left),
            [0.0, 0.5]
        );
        assert_eq!(
            downsample_chroma(&pixels, [2, 2], [0, 0], ChromaSiting::Bottom),
            [0.5, 1.0]
        );
    }

    #[test]
    fn pq_roundtrip_via_encode() {
        // Linear 2020 gray 1.0 (=1000 nits) encodes to PQ ~0.7518.
        let encoded = encode(
            [1.0, 1.0, 1.0],
            WorkingSpace::Linear2020,
            Output::HdrPq,
            ToneMap::None,
        );
        close(encoded, [0.7518, 0.7518, 0.7518], 1e-3);
        let back = to_linear(encoded, Transfer::Pq);
        close(back, [0.1, 0.1, 0.1], 1e-4);
    }

    #[test]
    fn encode_auto_tone_map_matches_output() {
        let rgb = [0.8, 0.4, 0.2];
        for (output, explicit) in [
            (Output::SdrSrgb, ToneMap::Aces),
            (Output::SdrBt709, ToneMap::Aces),
            (Output::SdrSrgbLimited, ToneMap::Aces),
            (Output::SdrBt709Limited, ToneMap::Aces),
            (Output::HdrPq, ToneMap::None),
            (Output::HdrHlg, ToneMap::None),
        ] {
            assert_eq!(
                encode(rgb, WorkingSpace::Linear709, output, ToneMap::Auto),
                encode(rgb, WorkingSpace::Linear709, output, explicit),
                "{output:?}"
            );
        }
    }

    #[test]
    fn bt709_and_limited_encode_code_values() {
        let black = [0.0, 0.0, 0.0];
        let white = [1.0, 1.0, 1.0];
        // Full-range BT.709: black 0, white 1, mid follows the OETF
        // and round-trips through `to_linear`.
        close(
            encode(
                black,
                WorkingSpace::Linear709,
                Output::SdrBt709,
                ToneMap::None,
            ),
            black,
            1e-6,
        );
        close(
            encode(
                white,
                WorkingSpace::Linear709,
                Output::SdrBt709,
                ToneMap::None,
            ),
            white,
            1e-6,
        );
        let mid = encode(
            [0.18, 0.5, 0.01],
            WorkingSpace::Linear709,
            Output::SdrBt709,
            ToneMap::None,
        );
        close(to_linear(mid, Transfer::Bt709), [0.18, 0.5, 0.01], 1e-5);
        // BT.709 transfer differs from sRGB at mid gray (darker here).
        let srgb_mid = encode(
            [0.18; 3],
            WorkingSpace::Linear709,
            Output::SdrSrgb,
            ToneMap::None,
        );
        assert!(mid[0] < srgb_mid[0], "{mid:?} vs {srgb_mid:?}");
        // Limited range: black at 16/255, white at 235/255, and
        // nothing outside that band even for out-of-range input.
        for output in [Output::SdrSrgbLimited, Output::SdrBt709Limited] {
            close(
                encode(black, WorkingSpace::Linear709, output, ToneMap::None),
                [16.0 / 255.0; 3],
                1e-6,
            );
            close(
                encode(white, WorkingSpace::Linear709, output, ToneMap::None),
                [235.0 / 255.0; 3],
                1e-6,
            );
            for v in [-1.0, 0.0, 0.25, 0.5, 1.0, 4.0] {
                let out = encode([v; 3], WorkingSpace::Linear709, output, ToneMap::None);
                assert!(
                    out.iter()
                        .all(|c| (16.0 / 255.0..=235.0 / 255.0).contains(c)),
                    "{output:?} at {v}: {out:?}"
                );
            }
        }
        // Limited is exactly the full-range value scaled into band.
        let full = encode(
            [0.18, 0.5, 0.01],
            WorkingSpace::Linear709,
            Output::SdrBt709,
            ToneMap::None,
        );
        let limited = encode(
            [0.18, 0.5, 0.01],
            WorkingSpace::Linear709,
            Output::SdrBt709Limited,
            ToneMap::None,
        );
        close(
            limited,
            full.map(|v| 219.0f32.mul_add(v, 16.0) / 255.0),
            1e-6,
        );
    }

    #[test]
    fn tone_map_monotonic_and_bounded() {
        for op in [ToneMap::Aces, ToneMap::AgX] {
            let mut prev = -1.0;
            for i in 0i16..=20 {
                let v = f32::from(i) * 0.5;
                let out = tone_map([v, v, v], op)[0];
                assert!(out >= prev, "{op:?} not monotonic at {v}");
                assert!(out < 1.05, "{op:?} unbounded at {v}: {out}");
                prev = out;
            }
        }
    }

    #[test]
    fn blend_modes() {
        let dst = [0.2, 0.4, 0.6, 1.0];
        let src = [0.5, 0.5, 0.5, 1.0];
        assert_eq!(blend(dst, src, Blend::Normal, 1.0), [0.5, 0.5, 0.5, 1.0]);
        let screen = blend(dst, src, Blend::Screen, 1.0);
        close([screen[0], screen[1], screen[2]], [0.6, 0.7, 0.8], 1e-6);
        let masked = blend(dst, [0.0, 0.0, 0.0, 0.5], Blend::AlphaMask, 1.0);
        assert_eq!(masked[3], 0.5);
    }
    #[test]
    fn chroma_siting_offsets_and_positions() {
        // H.273 types 0-5 in declaration order.
        let all = [
            (ChromaSiting::Left, [0.5, 1.0]),
            (ChromaSiting::Center, [1.0, 1.0]),
            (ChromaSiting::TopLeft, [0.5, 0.5]),
            (ChromaSiting::Top, [1.0, 0.5]),
            (ChromaSiting::BottomLeft, [0.5, 1.5]),
            (ChromaSiting::Bottom, [1.0, 1.5]),
        ];
        for (siting, offset) in all {
            assert_eq!(siting.offset(), offset, "{siting:?}");
            // At the sited center of block (0,0) the chroma position
            // is texel (0,0)'s center; one block over it is (1,1)'s.
            assert_eq!(chroma_sample_pos(offset, siting), [0.5, 0.5]);
            assert_eq!(
                chroma_sample_pos([offset[0] + 2.0, offset[1] + 2.0], siting),
                [1.5, 1.5]
            );
        }
        assert_eq!(ChromaSiting::default(), ChromaSiting::Left);
    }

    #[test]
    fn chroma_bilinear_depends_on_siting() {
        // 2x1 chroma plane, values 0 and 1: at luma x=1.5 (center
        // of the second luma column) Left siting (chroma centered
        // at x=0.5 and 2.5) interpolates halfway, Center siting
        // (centered at x=1.0 and 3.0) a quarter of the way.
        let plane = [0.0f32, 1.0];
        let left = sample_bilinear_plane(
            &plane,
            [2, 1],
            chroma_sample_pos([1.5, 0.5], ChromaSiting::Left),
        );
        let center = sample_bilinear_plane(
            &plane,
            [2, 1],
            chroma_sample_pos([1.5, 0.5], ChromaSiting::Center),
        );
        assert!((left - 0.5).abs() < 1e-6, "{left}");
        assert!((center - 0.25).abs() < 1e-6, "{center}");
        // Edge clamp: far outside returns the edge texel.
        assert_eq!(sample_bilinear_plane(&plane, [2, 1], [-10.0, 0.5]), 0.0);
        assert_eq!(sample_bilinear_plane(&plane, [2, 1], [10.0, 0.5]), 1.0);
    }

    #[test]
    fn layer_placement_is_actual_size_not_frame_stretch() {
        // 4x4 source in a larger frame: identity covers only 4x4 pixels.
        let t = Transform::identity();
        assert_eq!(layer_source_pos([3.5, 3.5], t, [4, 4]), Some([3.5, 3.5]));
        assert_eq!(layer_source_pos([4.5, 0.5], t, [4, 4]), None);
        assert_eq!(layer_source_pos([0.5, 10.5], t, [4, 4]), None);
    }

    #[test]
    fn layer_anchor_crop_and_flip() {
        // Crop the center 2x2 of a 4x4 source, scale 2x, anchor at the
        // crop center landing on frame (10, 10): covers 8..12 both axes.
        let t = Transform {
            translate: [10.0, 10.0],
            scale: [2.0, 2.0],
            rotation: 0.0,
            anchor: [1.0, 1.0],
            crop: Some(CropRect::new([1.0, 1.0], [2.0, 2.0])),
        };
        assert_eq!(
            layer_source_pos([10.5, 10.5], t, [4, 4]),
            Some([2.25, 2.25])
        );
        assert_eq!(layer_source_pos([7.5, 10.5], t, [4, 4]), None);
        assert!(layer_source_pos([8.5, 10.5], t, [4, 4]).is_some());
        assert!(layer_source_pos([11.5, 10.5], t, [4, 4]).is_some());
        assert_eq!(layer_source_pos([12.5, 10.5], t, [4, 4]), None);
        // Negative scale flips about the anchor (top-left here).
        let flip = Transform {
            translate: [4.0, 0.0],
            scale: [-1.0, 1.0],
            ..Transform::identity()
        };
        assert_eq!(layer_source_pos([0.5, 0.5], flip, [4, 4]), Some([3.5, 0.5]));
        assert_eq!(layer_source_pos([3.5, 0.5], flip, [4, 4]), Some([0.5, 0.5]));
    }

    #[test]
    fn layer_fit_preserves_aspect() {
        // 4x2 into 8x8: contain scales 2x (8x4, centered), cover 4x.
        let contain = Transform::fit_contain([8, 8], [4.0, 2.0]);
        assert_eq!(contain.scale, [2.0, 2.0]);
        assert_eq!(contain.translate, [4.0, 4.0]);
        assert_eq!(contain.anchor, [2.0, 1.0]);
        assert!(layer_source_pos([0.5, 2.5], contain, [4, 2]).is_some());
        assert_eq!(layer_source_pos([0.5, 1.5], contain, [4, 2]), None);
        let cover = Transform::fit_cover([8, 8], [4.0, 2.0]);
        assert_eq!(cover.scale, [4.0, 4.0]);
        assert!(layer_source_pos([0.5, 0.5], cover, [4, 2]).is_some());
        assert!(layer_source_pos([7.5, 7.5], cover, [4, 2]).is_some());
    }
}
