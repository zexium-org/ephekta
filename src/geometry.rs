//! GPU-driven instancing, SDF shapes/text, and weighted-blended OIT
//! (Phase 3).
//!
//! Instances are culled and tile-binned on the GPU (compute), then
//! rasterized per tile with signed-distance coverage. Transparency is
//! order-independent (weighted blended OIT), so instances need no
//! sorting. This compute path is used instead of mesh shaders because
//! it runs identically on lavapipe, WARP, and Metal; ngpu mesh
//! pipelines remain available for a later geometry-heavy phase.

use crate::gpu::Texture;

use crate::{Error, Result};

/// SDF shape kind for an [`Instance`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum Shape {
    #[default]
    RoundedRect,
    Ellipse,
    Ring,
    Capsule,
    /// SDF glyph sampled from the batch atlas texture.
    Glyph,
}

impl Shape {
    pub(crate) const fn code(self) -> f32 {
        match self {
            Self::RoundedRect => 0.0,
            Self::Ellipse => 1.0,
            Self::Ring => 2.0,
            Self::Capsule => 3.0,
            Self::Glyph => 4.0,
        }
    }
}

/// One instanced SDF shape or glyph, in frame pixel coordinates.
/// `color` is linear working-space RGBA (straight alpha).
/// `depth` is in `[0, 1]`, smaller is nearer (OIT weighting only).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Instance {
    pub center: [f32; 2],
    pub half_size: [f32; 2],
    pub rotation: f32,
    pub color: [f32; 4],
    pub depth: f32,
    pub shape: Shape,
    /// Corner radius (rect), ring width (ring), SDF threshold (glyph).
    pub param: f32,
    /// Glyph atlas UV rect `[u0, v0, u1, v1]`; unused for shapes.
    pub uv_rect: [f32; 4],
    /// Outline color (linear RGBA); alpha 0 disables the outline.
    pub outline_color: [f32; 4],
    /// Outline width in pixels (outside the shape edge).
    pub outline_width: f32,
}

impl Instance {
    #[must_use]
    pub const fn shape(
        shape: Shape,
        center: [f32; 2],
        half_size: [f32; 2],
        color: [f32; 4],
    ) -> Self {
        Self {
            center,
            half_size,
            rotation: 0.0,
            color,
            depth: 0.5,
            shape,
            param: 0.0,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            outline_color: [0.0, 0.0, 0.0, 0.0],
            outline_width: 0.0,
        }
    }

    #[must_use]
    pub const fn glyph(
        center: [f32; 2],
        half_size: [f32; 2],
        color: [f32; 4],
        uv_rect: [f32; 4],
    ) -> Self {
        let mut instance = Self::shape(Shape::Glyph, center, half_size, color);
        instance.uv_rect = uv_rect;
        instance.param = 0.5;
        instance
    }

    #[must_use]
    pub const fn with_rotation(mut self, rotation: f32) -> Self {
        self.rotation = rotation;
        self
    }

    #[must_use]
    pub const fn with_depth(mut self, depth: f32) -> Self {
        self.depth = depth;
        self
    }

    /// Shape parameter: corner radius (rect), ring width (ring), or
    /// SDF threshold (glyph).
    #[must_use]
    pub const fn with_param(mut self, param: f32) -> Self {
        self.param = param;
        self
    }

    #[must_use]
    pub const fn with_uv_rect(mut self, uv_rect: [f32; 4]) -> Self {
        self.uv_rect = uv_rect;
        self
    }

    /// Outline color (linear RGBA) and width in pixels; alpha 0
    /// disables the outline.
    #[must_use]
    pub const fn with_outline(mut self, color: [f32; 4], width: f32) -> Self {
        self.outline_color = color;
        self.outline_width = width;
        self
    }

    pub(crate) fn validate(&self) -> Result<()> {
        let values = [
            self.center[0],
            self.center[1],
            self.half_size[0],
            self.half_size[1],
            self.rotation,
            self.depth,
            self.param,
            self.outline_width,
        ];
        let ok = values.iter().all(|v| v.is_finite())
            && self.half_size.iter().all(|v| *v > 0.0)
            && self.color.iter().all(|v| v.is_finite())
            && self.uv_rect.iter().all(|v| v.is_finite())
            && self.outline_color.iter().all(|v| v.is_finite())
            && (0.0..=1.0).contains(&self.depth)
            && self.outline_width >= 0.0;
        if ok {
            Ok(())
        } else {
            Err(Error::InvalidInstance)
        }
    }

    /// Five `float4` lanes: geometry, color, misc, uv, outline.
    pub(crate) const fn pack(&self) -> [[f32; 4]; 5] {
        [
            [
                self.center[0],
                self.center[1],
                self.half_size[0],
                self.half_size[1],
            ],
            self.color,
            [self.rotation, self.depth, self.shape.code(), self.param],
            self.uv_rect,
            [
                self.outline_color[0],
                self.outline_color[1],
                self.outline_color[2],
                self.outline_width,
            ],
        ]
    }
}

/// A recorded instance batch. The atlas is required only when the
/// batch contains [`Shape::Glyph`] instances.
#[derive(Clone)]
pub(crate) struct InstanceBatch<'d> {
    pub instances: Vec<Instance>,
    pub atlas: Option<Texture<'d>>,
}
