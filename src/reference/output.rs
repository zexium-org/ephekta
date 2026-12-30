//! Blending, tone mapping, and output encoding mirrors.

use crate::{Blend, Output, Primaries, ToneMap, WorkingSpace};

use super::{convert_primaries, mul};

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
        Blend::Difference => (d - s).abs(),
        Blend::Exclusion => (2.0 * d).mul_add(-s, d + s),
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
