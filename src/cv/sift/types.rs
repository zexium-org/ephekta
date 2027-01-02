//! SIFT parameter/keypoint types and scale-space numerics
//! (slice 7). See the parent module docs.

use crate::cv::GrayImage;
use crate::{Error, Result};

/// Descriptor length: 4x4 spatial cells x 8 orientation bins.
pub const SIFT_DESCRIPTOR_LEN: usize = 128;

/// Image border excluded from extrema search (kornia's
/// `IMG_BORDER`).
pub const IMG_BORDER: u32 = 5;

/// Most orientation peaks kept per extremum.
pub const MAX_ORIENTATIONS: u32 = 4;

/// Candidate capacity when `max_keypoints` is unlimited.
pub const DEFAULT_CAPACITY: u32 = 1 << 16;

/// What [`crate::Ephekta::cv_sift_detect_and_compute`] runs.
///
/// The defaults match kornia-imgproc's `SiftConfig`
/// (itself `cv::SIFT::create`'s defaults): 3 layers per
/// octave, contrast threshold 0.04, edge threshold 10,
/// base sigma 1.6.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SiftParams {
    /// Octaves to build; 0 derives the count from the image
    /// size (kornia's `round(log2(min_dim)) - 2`, at least 1,
    /// at most 8).
    pub octaves: u32,
    /// Layers per octave in which extrema are searched
    /// (1..=5). The pyramid holds `layers + 3` Gaussian and
    /// `layers + 2` `DoG` planes per octave.
    pub layers: u32,
    /// Blur of the base image of octave 0.
    pub sigma: f32,
    /// Contrast rejection threshold, in gray units.
    pub contrast_threshold: f32,
    /// Edge rejection threshold (principal-curvature ratio).
    pub edge_threshold: f32,
    /// Most keypoints returned, strongest response first;
    /// 0 means unlimited (bounded by the candidate capacity,
    /// whose overflow is an error rather than a partial set).
    pub max_keypoints: u32,
}

impl Default for SiftParams {
    fn default() -> Self {
        Self {
            octaves: 0,
            layers: 3,
            sigma: 1.6,
            contrast_threshold: 0.04,
            edge_threshold: 10.0,
            max_keypoints: 0,
        }
    }
}

impl SiftParams {
    /// Parameters with the kornia defaults.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the octave count (0 = derive from image size).
    #[must_use]
    pub const fn with_octaves(mut self, octaves: u32) -> Self {
        self.octaves = octaves;
        self
    }

    /// Set the searched layers per octave (1..=5).
    #[must_use]
    pub const fn with_layers(mut self, layers: u32) -> Self {
        self.layers = layers;
        self
    }

    /// Set the base sigma.
    #[must_use]
    pub const fn with_sigma(mut self, sigma: f32) -> Self {
        self.sigma = sigma;
        self
    }

    /// Set the contrast threshold (gray units).
    #[must_use]
    pub const fn with_contrast_threshold(mut self, threshold: f32) -> Self {
        self.contrast_threshold = threshold;
        self
    }

    /// Set the edge threshold.
    #[must_use]
    pub const fn with_edge_threshold(mut self, threshold: f32) -> Self {
        self.edge_threshold = threshold;
        self
    }

    /// Set the keypoint cap (0 = unlimited).
    #[must_use]
    pub const fn with_max_keypoints(mut self, max_keypoints: u32) -> Self {
        self.max_keypoints = max_keypoints;
        self
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if self.octaves > 8 {
            return Err(Error::InvalidCv("SIFT octaves must be in 0..=8"));
        }
        if !(1..=5).contains(&self.layers) {
            return Err(Error::InvalidCv("SIFT layers must be in 1..=5"));
        }
        if !self.sigma.is_finite() || self.sigma <= 0.0 {
            return Err(Error::InvalidCv("SIFT sigma must be positive"));
        }
        if !self.contrast_threshold.is_finite() || self.contrast_threshold < 0.0 {
            return Err(Error::InvalidCv(
                "SIFT contrast threshold must be finite and non-negative",
            ));
        }
        if !self.edge_threshold.is_finite() || self.edge_threshold <= 0.0 {
            return Err(Error::InvalidCv("SIFT edge threshold must be positive"));
        }
        Ok(())
    }

    /// Octaves built for an image of `size`.
    pub(crate) fn octave_count(&self, size: [u32; 2]) -> u32 {
        if self.octaves > 0 {
            return self.octaves;
        }
        let min_dim = f64::from(size[0].min(size[1]).max(1));
        let v = min_dim.ln() / std::f64::consts::LN_2 - 2.0;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "log2 of an image size is a small integer after rounding"
        )]
        let derived = v.round_ties_even() as i64;
        u32::try_from(derived.clamp(1, 8)).unwrap_or(1)
    }

    /// Absolute sigma of Gaussian layer `layer` within an
    /// octave (before the octave's `2^octave` scale).
    pub(crate) fn layer_sigma(&self, layer: f32) -> f32 {
        self.sigma * (layer / self.layers as f32).exp2()
    }
}

/// One SIFT keypoint, in base-image pixel coordinates
/// (pixel centers at integer coordinates).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SiftKeypoint {
    pub x: f32,
    pub y: f32,
    /// Diameter of the meaningful neighbourhood, in
    /// base-image pixels (`2 * sigma * 2^(octave +
    /// (layer + xi) / layers)`).
    pub size: f32,
    /// Dominant orientation in degrees, `[0, 360)`, in
    /// kornia's convention (gradient angle with the image
    /// y axis flipped, as in `OpenCV`).
    pub angle: f32,
    /// Absolute refined `DoG` contrast, in gray units.
    pub response: f32,
    pub octave: u32,
    /// Layer within the octave the extremum refined to
    /// (1..=layers).
    pub layer: u32,
}

/// Keypoints plus their descriptors, index-aligned.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SiftFeatures {
    pub keypoints: Vec<SiftKeypoint>,
    pub descriptors: Vec<[f32; SIFT_DESCRIPTOR_LEN]>,
}

/// One octave of the SIFT scale space.
#[derive(Clone)]
#[non_exhaustive]
pub struct SiftOctave<'d> {
    pub size: [u32; 2],
    /// `layers + 3` Gaussian planes, blur increasing.
    pub gaussian: Vec<GrayImage<'d>>,
    /// `layers + 2` difference-of-Gaussian planes,
    /// `dog[i] = gaussian[i + 1] - gaussian[i]`.
    pub dog: Vec<GrayImage<'d>>,
}

/// The Gaussian/DoG scale space of a gray image.
#[derive(Clone)]
#[non_exhaustive]
pub struct SiftPyramid<'d> {
    pub octaves: Vec<SiftOctave<'d>>,
}

/// Gaussian kernel for `sigma`, kornia's
/// `gaussian_kernel_f32`: tap count
/// `round_ties_even(sigma * 8 + 1) | 1`, evaluated on
/// doubled coordinates in f64 and mirrored exactly.
pub fn gaussian_kernel(sigma: f64) -> Vec<f32> {
    let n = {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "sigma is validated small; the tap count fits i64"
        )]
        let rounded = (sigma * 8.0 + 1.0).round_ties_even() as i64;
        usize::try_from(rounded | 1).unwrap_or(1).max(1)
    };
    let scale2x = -0.125 / (sigma * sigma);
    let n2 = (n - 1) / 2;
    let mut values = Vec::with_capacity(n2);
    let mut sum = 0.0f64;
    let mut x = 1i64 - n as i64;
    for _ in 0..n2 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "doubled coordinates are small exact integers"
        )]
        let t = ((x * x) as f64 * scale2x).exp();
        values.push(t);
        sum += t;
        x += 2;
    }
    sum = sum * 2.0 + 1.0;
    let mul1 = 1.0 / sum;
    let mut result = vec![0.0f32; n];
    for (i, &v) in values.iter().enumerate() {
        #[expect(clippy::cast_possible_truncation, reason = "kernel taps narrow to f32")]
        let t = (v * mul1) as f32;
        result[i] = t;
        result[n - 1 - i] = t;
    }
    #[expect(clippy::cast_possible_truncation, reason = "kernel taps narrow to f32")]
    {
        result[n2] = mul1 as f32;
    }
    result
}

/// Incremental blur sigma from layer `layer - 1` to
/// `layer`; layer 0 is the base blur from the assumed
/// 0.5 px input blur (kornia's `base_sig_diff` /
/// `layer_sigmas`).
pub fn incremental_sigma(params: &SiftParams, layer: u32) -> f64 {
    let sigma = f64::from(params.sigma);
    if layer == 0 {
        return (sigma * sigma - 0.25).max(0.01).sqrt();
    }
    let k = 2f64.powf(1.0 / f64::from(params.layers));
    let prev = k.powf(f64::from(layer - 1)) * sigma;
    let total = prev * k;
    (total * total - prev * prev).sqrt()
}

/// A refined extremum before orientation assignment, in
/// octave coordinates.
#[derive(Debug, Clone, Copy)]
pub struct Candidate {
    pub x: f32,
    pub y: f32,
    /// Refined layer position (`layer + xi`).
    pub layer_pos: f32,
    pub response: f32,
    pub octave: u32,
}

impl Candidate {
    #[expect(clippy::missing_const_for_fn, reason = "f32::round is not const")]
    pub fn layer(&self) -> u32 {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "refined layer position rounds to 1..=layers"
        )]
        let layer = self.layer_pos.round() as u32;
        layer
    }
}
