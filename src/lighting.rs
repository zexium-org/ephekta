//! Lighting / ray tracing (Phase 5): visibility buffer, deferred
//! shading, soft shadows, reflection / refraction, SVGF denoising.
//!
//! Scene primitives are lit quads in frame pixel space (`x`, `y` in
//! pixels, `z` depth in pixels, smaller is nearer). A visibility pass
//! writes the nearest quad id + depth + normal per pixel; a shade pass
//! evaluates lights against that buffer only (slim G-buffer: one
//! `Rgba16Float` target, no albedo/normal MRTs).
//!
//! Shadows have two paths with identical inputs:
//! - [`ShadowMode::Analytic`] (default): deterministic ray/quad
//!   intersection in compute. Runs identically on lavapipe, WARP, and
//!   Metal, and is the CI reference path.
//! - [`ShadowMode::RayQuery`]: ngpu BLAS/TLAS + inline `RayQuery`.
//!   Selected explicitly only, and errors when the adapter lacks
//!   `RAY_QUERY` instead of falling back silently. The earlier ngpu
//!   DX12 ray-query access violation was traced to a pending-deletion
//!   lifetime bug and fixed in ngpu #73; whether WARP is clean is
//!   judged by the `ray_query_shadow` CI test, which runs wherever
//!   the adapter reports `RAY_QUERY` (see README Testing).
//!
//! Hybrid GI (Phase 6, item 9): emissive quads act as area lights.
//! Each shaded pixel gathers irradiance from every other emissive
//! quad (form-factor approximation: emitter area and facing cosines
//! over squared distance), occluded by the same analytic ray/quad
//! test as shadows, then denoised by the SVGF stages below. Screen-
//! space-only GI was rejected: it cannot see emissive layers outside
//! the frame, which is exactly the video-editor case (neon text
//! lighting a floor). Controlled by
//! [`LightingOptions::gi_strength`]; 0 disables it.
//!
//! SVGF: temporal accumulation against the previous frame's shaded
//! result (kept in [`crate::Ephekta`]), then edge-aware à-trous
//! iterations guided by visibility depth/id. History is dropped when
//! the frame size changes, or on demand with
//! [`crate::Ephekta::reset_history`] (scene cut / seek).

use crate::{Error, Result};

mod reference;

pub use reference::{reference_fresnel, reference_gi, reference_shadow};

/// One lit quad. Colors are linear working-space RGB.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct LitQuad {
    /// Center `[x, y, z]`; x/y in frame pixels, z depth (smaller nearer).
    pub center: [f32; 3],
    pub half_size: [f32; 2],
    /// Rotation around z, radians.
    pub rotation: f32,
    /// Surface normal (need not be normalized; zero means facing camera).
    pub normal: [f32; 3],
    pub albedo: [f32; 3],
    pub emissive: [f32; 3],
    /// 0 = mirror-smooth, 1 = fully rough.
    pub roughness: f32,
    /// 0 = dielectric, 1 = metal (tinted reflection, no diffuse).
    pub metalness: f32,
    /// 0 = opaque, 1 = fully transmissive (refraction sample).
    pub transmission: f32,
    /// Index of refraction for transmission; 1.5 is glass-like.
    pub ior: f32,
    pub opacity: f32,
}

impl LitQuad {
    #[must_use]
    pub const fn new(center: [f32; 3], half_size: [f32; 2], albedo: [f32; 3]) -> Self {
        Self {
            center,
            half_size,
            rotation: 0.0,
            normal: [0.0, 0.0, -1.0],
            albedo,
            emissive: [0.0; 3],
            roughness: 0.8,
            metalness: 0.0,
            transmission: 0.0,
            ior: 1.5,
            opacity: 1.0,
        }
    }

    #[must_use]
    pub const fn with_rotation(mut self, rotation: f32) -> Self {
        self.rotation = rotation;
        self
    }

    #[must_use]
    pub const fn with_normal(mut self, normal: [f32; 3]) -> Self {
        self.normal = normal;
        self
    }

    #[must_use]
    pub const fn with_emissive(mut self, emissive: [f32; 3]) -> Self {
        self.emissive = emissive;
        self
    }

    #[must_use]
    pub const fn with_roughness(mut self, roughness: f32) -> Self {
        self.roughness = roughness;
        self
    }

    #[must_use]
    pub const fn with_metalness(mut self, metalness: f32) -> Self {
        self.metalness = metalness;
        self
    }

    #[must_use]
    pub const fn with_transmission(mut self, transmission: f32) -> Self {
        self.transmission = transmission;
        self
    }

    #[must_use]
    pub const fn with_ior(mut self, ior: f32) -> Self {
        self.ior = ior;
        self
    }

    #[must_use]
    pub const fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity;
        self
    }

    pub(crate) fn validate(&self) -> Result<()> {
        let finite = self.center.iter().all(|v| v.is_finite())
            && self.half_size.iter().all(|v| v.is_finite() && *v > 0.0)
            && self.rotation.is_finite()
            && self.normal.iter().all(|v| v.is_finite())
            && self.albedo.iter().all(|v| v.is_finite())
            && self.emissive.iter().all(|v| v.is_finite())
            && self.roughness.is_finite()
            && self.metalness.is_finite()
            && self.transmission.is_finite()
            && self.ior.is_finite()
            && self.ior >= 1.0
            && self.opacity.is_finite();
        if finite {
            Ok(())
        } else {
            Err(Error::InvalidLighting)
        }
    }

    /// Six `float4` lanes (see `shader/lighting_common.slang`).
    pub(crate) const fn pack(&self) -> [[f32; 4]; 6] {
        [
            [self.center[0], self.center[1], self.center[2], self.opacity],
            [
                self.half_size[0],
                self.half_size[1],
                self.rotation,
                self.roughness.clamp(0.0, 1.0),
            ],
            [
                self.albedo[0],
                self.albedo[1],
                self.albedo[2],
                self.metalness.clamp(0.0, 1.0),
            ],
            [
                self.emissive[0],
                self.emissive[1],
                self.emissive[2],
                self.transmission.clamp(0.0, 1.0),
            ],
            [self.normal[0], self.normal[1], self.normal[2], self.ior],
            [0.0; 4],
        ]
    }
}

/// Light source. `radius` is the emitter size in pixels; larger means
/// softer shadows (more penumbra), sampled with `samples` taps.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Light {
    Directional {
        /// Direction the light travels.
        direction: [f32; 3],
        color: [f32; 3],
        intensity: f32,
        radius: f32,
    },
    Point {
        position: [f32; 3],
        color: [f32; 3],
        intensity: f32,
        radius: f32,
    },
}

impl Light {
    pub(crate) fn validate(&self) -> Result<()> {
        let (v, color, intensity, radius) = match self {
            Self::Directional {
                direction,
                color,
                intensity,
                radius,
            } => (*direction, *color, *intensity, *radius),
            Self::Point {
                position,
                color,
                intensity,
                radius,
            } => (*position, *color, *intensity, *radius),
        };
        let ok = v.iter().all(|x| x.is_finite())
            && color.iter().all(|x| x.is_finite())
            && intensity.is_finite()
            && intensity >= 0.0
            && radius.is_finite()
            && radius >= 0.0;
        if ok {
            Ok(())
        } else {
            Err(Error::InvalidLighting)
        }
    }

    /// Three `float4` lanes: vector+kind, color+intensity, radius.
    pub(crate) const fn pack(&self) -> [[f32; 4]; 3] {
        match self {
            Self::Directional {
                direction,
                color,
                intensity,
                radius,
            } => [
                [direction[0], direction[1], direction[2], 0.0],
                [color[0], color[1], color[2], *intensity],
                [*radius, 0.0, 0.0, 0.0],
            ],
            Self::Point {
                position,
                color,
                intensity,
                radius,
            } => [
                [position[0], position[1], position[2], 1.0],
                [color[0], color[1], color[2], *intensity],
                [*radius, 0.0, 0.0, 0.0],
            ],
        }
    }
}

/// Shadow evaluation path. See module docs for why ray query is opt-in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum ShadowMode {
    #[default]
    Analytic,
    RayQuery,
}

/// Lighting pass options.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct LightingOptions {
    pub shadow_mode: ShadowMode,
    /// Shadow taps per light (1 = hard shadow). Clamped to 1..=64.
    pub shadow_samples: u32,
    /// Ambient term added before lights (linear RGB).
    pub ambient: [f32; 3],
    /// Environment color for reflections (linear RGB).
    pub environment: [f32; 3],
    /// SVGF à-trous iterations; 0 disables denoising.
    pub denoise_iterations: u32,
    /// Temporal accumulation weight of the current frame, in (0, 1].
    /// 1 disables history reuse.
    pub temporal_alpha: f32,
    /// Hybrid GI strength: emissive quads as area lights (see module
    /// docs). 0 disables, 1 is physical scale for this approximation.
    pub gi_strength: f32,
}

impl Default for LightingOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl LightingOptions {
    /// Analytic shadows (8 taps), SVGF denoise, GI at strength 1.
    /// Adjust with the `with_*` methods; struct literals are not
    /// part of the API.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            shadow_mode: ShadowMode::Analytic,
            shadow_samples: 8,
            ambient: [0.03; 3],
            environment: [0.1, 0.12, 0.16],
            denoise_iterations: 2,
            temporal_alpha: 0.2,
            gi_strength: 1.0,
        }
    }

    #[must_use]
    pub const fn with_shadow_mode(mut self, shadow_mode: ShadowMode) -> Self {
        self.shadow_mode = shadow_mode;
        self
    }

    #[must_use]
    pub const fn with_shadow_samples(mut self, shadow_samples: u32) -> Self {
        self.shadow_samples = shadow_samples;
        self
    }

    #[must_use]
    pub const fn with_ambient(mut self, ambient: [f32; 3]) -> Self {
        self.ambient = ambient;
        self
    }

    #[must_use]
    pub const fn with_environment(mut self, environment: [f32; 3]) -> Self {
        self.environment = environment;
        self
    }

    #[must_use]
    pub const fn with_denoise_iterations(mut self, denoise_iterations: u32) -> Self {
        self.denoise_iterations = denoise_iterations;
        self
    }

    #[must_use]
    pub const fn with_temporal_alpha(mut self, temporal_alpha: f32) -> Self {
        self.temporal_alpha = temporal_alpha;
        self
    }

    #[must_use]
    pub const fn with_gi_strength(mut self, gi_strength: f32) -> Self {
        self.gi_strength = gi_strength;
        self
    }
}

impl LightingOptions {
    pub(crate) fn validate(&self) -> Result<()> {
        let ok = self.ambient.iter().all(|v| v.is_finite())
            && self.environment.iter().all(|v| v.is_finite())
            && self.temporal_alpha.is_finite()
            && self.temporal_alpha > 0.0
            && self.temporal_alpha <= 1.0
            && self.denoise_iterations <= 5
            && self.gi_strength.is_finite()
            && self.gi_strength >= 0.0;
        if ok {
            Ok(())
        } else {
            Err(Error::InvalidLighting)
        }
    }
}

/// A recorded lighting scene.
#[derive(Clone)]
pub(crate) struct LightingScene {
    pub quads: Vec<LitQuad>,
    pub lights: Vec<Light>,
    pub options: LightingOptions,
}
