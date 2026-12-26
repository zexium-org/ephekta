//! Temporal anti-aliasing and spatial upscaling (Phase 6, item 16).
//!
//! TAA resolve clamps history to the current frame's 3x3 neighborhood
//! (variance-style rejection without moments) and blends with a fixed
//! current-frame weight. Pair it with [`jitter`] offsets applied to
//! layer transforms / instance positions by the caller; ephekta does
//! not move scene content itself.
//!
//! Upscaling is ephekta's own edge-aware reconstruction (Catmull-Rom
//! bicubic plus a detail-boost term), not an FSR port: the plan
//! required a license check before porting FSR, and this avoids the
//! question entirely. Quality is measured with [`psnr`] in tests
//! before any stronger claim is made.

use crate::{Error, Result};

/// TAA resolve options, recorded with [`crate::Frame::taa`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct TaaOptions {
    /// Weight of the current frame, in (0, 1]. 1 disables history.
    /// 0.1..=0.25 is typical; smaller is smoother and ghostier.
    pub current_weight: f32,
}

impl Default for TaaOptions {
    fn default() -> Self {
        Self::new(0.15)
    }
}

impl TaaOptions {
    /// `current_weight` in (0, 1]; 1 disables history.
    #[must_use]
    pub const fn new(current_weight: f32) -> Self {
        Self { current_weight }
    }

    #[must_use]
    pub const fn with_current_weight(mut self, current_weight: f32) -> Self {
        self.current_weight = current_weight;
        self
    }

    pub(crate) fn validate(self) -> Result<()> {
        if self.current_weight.is_finite()
            && self.current_weight > 0.0
            && self.current_weight <= 1.0
        {
            Ok(())
        } else {
            Err(Error::InvalidTemporal)
        }
    }
}

/// Spatial upscale options, recorded with [`crate::Frame::upscale`].
/// Applied after TAA, before output conversion; the output frame
/// takes `target` size.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct UpscaleOptions {
    /// Output size in pixels. Each axis must be within 1x..=4x of the
    /// frame size (downscaling is a different operation).
    pub target: [u32; 2],
    /// Detail boost: 0 is plain bicubic, 1 doubles the bicubic-vs-
    /// bilinear detail term. Range 0..=2.
    pub sharpness: f32,
}

impl UpscaleOptions {
    #[must_use]
    pub const fn new(target: [u32; 2]) -> Self {
        Self {
            target,
            sharpness: 0.5,
        }
    }

    #[must_use]
    pub const fn with_target(mut self, target: [u32; 2]) -> Self {
        self.target = target;
        self
    }

    #[must_use]
    pub const fn with_sharpness(mut self, sharpness: f32) -> Self {
        self.sharpness = sharpness;
        self
    }

    pub(crate) fn validate(&self, frame_size: [u32; 2]) -> Result<()> {
        let ok = self.sharpness.is_finite()
            && (0.0..=2.0).contains(&self.sharpness)
            && self
                .target
                .iter()
                .zip(frame_size)
                .all(|(t, f)| *t >= f && *t <= f.saturating_mul(4));
        if ok {
            Ok(())
        } else {
            Err(Error::InvalidTemporal)
        }
    }
}

/// Halton(2,3) sub-pixel jitter offset in pixels, centered on zero.
/// Cycle `frame_index` per rendered frame and add the offset to
/// layer translations (scaled by each layer's scale) for TAA.
#[must_use]
#[expect(clippy::cast_precision_loss)]
pub fn jitter(frame_index: u32) -> [f32; 2] {
    fn halton(mut index: u32, base: u32) -> f32 {
        let mut fraction = 1.0f32;
        let mut result = 0.0f32;
        index += 1;
        while index > 0 {
            fraction /= base as f32;
            result = fraction.mul_add((index % base) as f32, result);
            index /= base;
        }
        result
    }
    [
        halton(frame_index % 64, 2) - 0.5,
        halton(frame_index % 64, 3) - 0.5,
    ]
}

/// Peak signal-to-noise ratio in dB between two RGB pixel sets.
///
/// Alpha is ignored. `peak` is the signal peak (1.0 for normalized
/// linear). Identical inputs return infinity.
#[must_use]
#[expect(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn psnr(a: &[[f32; 4]], b: &[[f32; 4]], peak: f32) -> f32 {
    if a.is_empty() || a.len() != b.len() || peak <= 0.0 {
        return f32::NAN;
    }
    let mut sum = 0.0f64;
    for (pa, pb) in a.iter().zip(b) {
        for (ca, cb) in pa.iter().zip(pb.iter()).take(3) {
            let d = f64::from(ca - cb);
            sum = d.mul_add(d, sum);
        }
    }
    let mse = sum / (a.len() * 3) as f64;
    if mse <= 0.0 {
        return f32::INFINITY;
    }
    (10.0 * (f64::from(peak) * f64::from(peak) / mse).log10()) as f32
}

/// CPU reference: TAA resolve of one pixel (matches the shader).
/// `history` is clamped into `[neighborhood_min, neighborhood_max]`
/// per channel before blending.
#[must_use]
pub fn taa_resolve(
    current: [f32; 4],
    history: [f32; 4],
    neighborhood_min: [f32; 4],
    neighborhood_max: [f32; 4],
    current_weight: f32,
) -> [f32; 4] {
    let mut out = [0.0; 4];
    for ((((o, cur), hist), lo), hi) in out
        .iter_mut()
        .zip(current)
        .zip(history)
        .zip(neighborhood_min)
        .zip(neighborhood_max)
    {
        let clamped = hist.clamp(lo, hi);
        *o = (cur - clamped).mul_add(current_weight, clamped);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jitter_stays_in_pixel_and_cycles() {
        for i in 0..256 {
            let j = jitter(i);
            assert!(j[0].abs() < 0.5 && j[1].abs() < 0.5, "{j:?}");
        }
        assert_eq!(jitter(0), jitter(64));
        assert_ne!(jitter(0), jitter(1));
    }

    #[test]
    fn psnr_identity_and_noise() {
        let a = [[0.5, 0.5, 0.5, 1.0]; 16];
        assert!(psnr(&a, &a, 1.0).is_infinite());
        let b = [[0.6, 0.5, 0.5, 1.0]; 16];
        let v = psnr(&a, &b, 1.0);
        assert!(v > 20.0 && v < 30.0, "{v}");
        assert!(psnr(&a, &[], 1.0).is_nan());
    }

    #[test]
    fn taa_clamps_ghost_history() {
        // History far outside the neighborhood is clamped, not kept.
        let out = taa_resolve([0.5; 4], [10.0; 4], [0.4; 4], [0.6; 4], 0.15);
        assert!((out[0] - 0.585).abs() < 1e-6, "{out:?}");
        assert!(
            TaaOptions {
                current_weight: 0.0
            }
            .validate()
            .is_err()
        );
        assert!(UpscaleOptions::new([32, 64]).validate([64, 64]).is_err());
        assert!(UpscaleOptions::new([256, 256]).validate([64, 64]).is_ok());
        assert!(UpscaleOptions::new([512, 64]).validate([64, 64]).is_err());
    }
}
