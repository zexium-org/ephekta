//! Post effects (Phase 4): bloom, blur family, distortion, grading.
//! All effects run in the linear working space, after compositing and
//! geometry, before output conversion.

use crate::gpu::Texture;

use crate::{Error, Result};

/// One post effect, recorded with [`crate::Frame::effect`] and applied
/// in recording order.
#[derive(Clone)]
#[non_exhaustive]
pub enum Effect<'d> {
    /// Dual-filter bloom: soft-knee threshold extract, tent downsample
    /// chain, tent upsample accumulation, additive composite.
    /// `levels` is the downsample depth (1..=8), clamped to the frame.
    Bloom {
        threshold: f32,
        knee: f32,
        strength: f32,
        levels: u32,
    },
    /// Separable Gaussian blur. `sigma` in pixels.
    GaussianBlur { sigma: f32 },
    /// Zoom blur toward `center` (normalized 0..1). `strength` is the
    /// fraction of the center distance smeared.
    RadialBlur {
        center: [f32; 2],
        strength: f32,
        samples: u32,
    },
    /// Motion-style blur along `angle` (radians), `length` in pixels.
    DirectionalBlur {
        angle: f32,
        length: f32,
        samples: u32,
    },
    /// Radial RGB split; `amount` in pixels at the frame corner.
    ChromaticAberration { amount: f32 },
    /// UV displacement by a map texture (RG = signed offset, 0.5 = zero),
    /// `scale` in pixels.
    Displacement { map: Texture<'d>, scale: f32 },
    /// Lift / gamma / gain color wheels plus saturation.
    /// Identity: lift 0, gamma 1, gain 1, saturation 1.
    Grade {
        lift: [f32; 3],
        gamma: [f32; 3],
        gain: [f32; 3],
        saturation: f32,
    },
    /// Per-channel cubic curves: `a*x^3 + b*x^2 + c*x + d`.
    /// Identity coefficients are `[0, 0, 1, 0]`.
    Curves { rgb: [[f32; 4]; 3] },
    /// HSL adjustment, optionally restricted to a hue range.
    /// `hue_width >= 360` means global. Angles in degrees.
    Hsl {
        hue_shift: f32,
        saturation: f32,
        lightness: f32,
        hue_center: f32,
        hue_width: f32,
    },
    /// 3D LUT, `size^3` RGB entries, red fastest. Sampled trilinearly
    /// over the clamped 0..1 input range.
    Lut3d { size: u32, data: Vec<[f32; 3]> },
    /// Depth of field (Phase 6, item 13): gather bokeh over a disc
    /// (or a polygon when `blades >= 3`) whose radius follows the
    /// circle of confusion from `depth` (R channel, same units as
    /// `focus_depth`). `aperture` scales the `CoC`: radius in pixels is
    /// `aperture * |depth - focus| / max(depth, eps)`, clamped to
    /// `max_radius`. In-focus pixels are unchanged.
    DepthOfField {
        depth: Texture<'d>,
        focus_depth: f32,
        aperture: f32,
        max_radius: f32,
        blades: u32,
    },
    /// Motion blur (Phase 6, item 13): gather along `velocity`
    /// (RG channels, pixels per frame) over `shutter` of a frame
    /// (1.0 = full-frame exposure), `samples` taps.
    MotionBlur {
        velocity: Texture<'d>,
        shutter: f32,
        samples: u32,
    },
}

fn finite(values: &[f32]) -> bool {
    values.iter().all(|v| v.is_finite())
}

impl Effect<'_> {
    /// # Errors
    ///
    /// Non-finite or out-of-range parameters.
    pub fn validate(&self) -> Result<()> {
        let ok = match self {
            Self::Bloom {
                threshold,
                knee,
                strength,
                levels,
            } => {
                finite(&[*threshold, *knee, *strength])
                    && *threshold >= 0.0
                    && (0.0..=1.0).contains(knee)
                    && *strength >= 0.0
                    && (1..=8).contains(levels)
            }
            Self::GaussianBlur { sigma } => sigma.is_finite() && *sigma > 0.0 && *sigma <= 64.0,
            Self::RadialBlur {
                center,
                strength,
                samples,
            } => {
                finite(center)
                    && strength.is_finite()
                    && (0.0..=1.0).contains(strength)
                    && (1..=64).contains(samples)
            }
            Self::DirectionalBlur {
                angle,
                length,
                samples,
            } => finite(&[*angle, *length]) && *length >= 0.0 && (1..=64).contains(samples),
            Self::ChromaticAberration { amount } => amount.is_finite(),
            Self::Displacement { scale, .. } => scale.is_finite(),
            Self::Grade {
                lift,
                gamma,
                gain,
                saturation,
            } => {
                finite(lift)
                    && finite(gamma)
                    && finite(gain)
                    && saturation.is_finite()
                    && gamma.iter().all(|g| *g > 0.0)
            }
            Self::Curves { rgb } => rgb.iter().all(|c| finite(c)),
            Self::Hsl {
                hue_shift,
                saturation,
                lightness,
                hue_center,
                hue_width,
            } => {
                finite(&[*hue_shift, *saturation, *lightness, *hue_center, *hue_width])
                    && *hue_width > 0.0
            }
            Self::Lut3d { size, data } => {
                (2..=64).contains(size)
                    && data.len() == (*size as usize).pow(3)
                    && data.iter().all(|c| finite(c))
            }
            Self::DepthOfField {
                focus_depth,
                aperture,
                max_radius,
                blades,
                ..
            } => {
                finite(&[*focus_depth, *aperture, *max_radius])
                    && *focus_depth > 0.0
                    && *aperture >= 0.0
                    && *max_radius >= 0.0
                    && *max_radius <= 128.0
                    && (*blades == 0 || (3..=12).contains(blades))
            }
            Self::MotionBlur {
                shutter, samples, ..
            } => shutter.is_finite() && (0.0..=4.0).contains(shutter) && (1..=64).contains(samples),
        };
        if ok {
            Ok(())
        } else {
            Err(Error::InvalidEffect)
        }
    }
}

/// CPU reference: soft-knee bloom extract (matches the shader).
#[must_use]
pub fn bloom_extract(rgb: [f32; 3], threshold: f32, knee: f32) -> [f32; 3] {
    let [r, g, b] = rgb;
    let luma = 0.0722f32.mul_add(b, 0.7152f32.mul_add(g, 0.2126 * r));
    let soft = (luma - threshold + knee).clamp(0.0, 2.0 * knee.max(1e-6));
    let soft = soft * soft / 4.0f32.mul_add(knee.max(1e-6), 1e-6);
    let contribution = soft.max(luma - threshold) / luma.max(1e-6);
    [r * contribution, g * contribution, b * contribution]
}

/// CPU reference: lift/gamma/gain + saturation (matches the shader).
#[must_use]
pub fn grade_pixel(
    rgb: [f32; 3],
    lift: [f32; 3],
    gamma: [f32; 3],
    gain: [f32; 3],
    saturation: f32,
) -> [f32; 3] {
    let mut out = [0.0; 3];
    for (o, (v, (l, (ga, gm)))) in out.iter_mut().zip(
        rgb.iter()
            .zip(lift.iter().zip(gain.iter().zip(gamma.iter()))),
    ) {
        let x = v.mul_add(*ga, l * (1.0 - v.clamp(0.0, 1.0)));
        *o = x.max(0.0).powf(1.0 / gm);
    }
    let [r, g, b] = out;
    let luma = 0.0722f32.mul_add(b, 0.7152f32.mul_add(g, 0.2126 * r));
    for v in &mut out {
        *v = (*v - luma).mul_add(saturation, luma);
    }
    out
}

/// CPU reference: trilinear 3D LUT sample (matches the shader).
#[must_use]
#[expect(
    clippy::indexing_slicing,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::needless_range_loop
)]
pub fn lut_sample(data: &[[f32; 3]], size: u32, rgb: [f32; 3]) -> [f32; 3] {
    let n = size as usize;
    let coord = |v: f32| v.clamp(0.0, 1.0) * (size - 1) as f32;
    let (x, y, z) = (coord(rgb[0]), coord(rgb[1]), coord(rgb[2]));
    let (x0, y0, z0) = (x as usize, y as usize, z as usize);
    let (x1, y1, z1) = (
        (x0 + 1).min(n - 1),
        (y0 + 1).min(n - 1),
        (z0 + 1).min(n - 1),
    );
    let (fx, fy, fz) = (x - x0 as f32, y - y0 as f32, z - z0 as f32);
    let at = |ix: usize, iy: usize, iz: usize| data[(iz * n + iy) * n + ix];
    let mut out = [0.0; 3];
    for i in 0..3 {
        let c00 = at(x1, y0, z0)[i].mul_add(fx, at(x0, y0, z0)[i] * (1.0 - fx));
        let c10 = at(x1, y1, z0)[i].mul_add(fx, at(x0, y1, z0)[i] * (1.0 - fx));
        let c01 = at(x1, y0, z1)[i].mul_add(fx, at(x0, y0, z1)[i] * (1.0 - fx));
        let c11 = at(x1, y1, z1)[i].mul_add(fx, at(x0, y1, z1)[i] * (1.0 - fx));
        let c0 = c10.mul_add(fy, c00 * (1.0 - fy));
        let c1 = c11.mul_add(fy, c01 * (1.0 - fy));
        out[i] = c1.mul_add(fz, c0 * (1.0 - fz));
    }
    out
}

/// CPU reference: circle-of-confusion radius in pixels (matches the
/// shader). Zero at the focus depth.
#[must_use]
pub fn coc_radius(depth: f32, focus_depth: f32, aperture: f32, max_radius: f32) -> f32 {
    (aperture * (depth - focus_depth).abs() / depth.max(1e-6)).min(max_radius)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_lut_and_grade() {
        let mut data = Vec::new();
        for z in 0u8..2 {
            for y in 0u8..2 {
                for x in 0u8..2 {
                    data.push([f32::from(x), f32::from(y), f32::from(z)]);
                }
            }
        }
        assert_eq!(lut_sample(&data, 2, [0.25, 0.5, 0.75]), [0.25, 0.5, 0.75]);
        let g = grade_pixel([0.2, 0.4, 0.6], [0.0; 3], [1.0; 3], [1.0; 3], 1.0);
        for (a, b) in g.iter().zip([0.2, 0.4, 0.6]) {
            assert!((a - b).abs() < 1e-6);
        }
        assert_eq!(bloom_extract([0.1; 3], 1.0, 0.5), [0.0; 3]);
        assert_eq!(coc_radius(10.0, 10.0, 50.0, 32.0), 0.0);
        assert!((coc_radius(20.0, 10.0, 50.0, 32.0) - 25.0).abs() < 1e-6);
        assert_eq!(coc_radius(1000.0, 10.0, 50.0, 32.0), 32.0);
    }

    #[test]
    fn validation_rejects_bad_params() {
        assert!(Effect::GaussianBlur { sigma: f32::NAN }.validate().is_err());
        assert!(
            Effect::Lut3d {
                size: 2,
                data: vec![[0.0; 3]; 7]
            }
            .validate()
            .is_err()
        );
    }
}
