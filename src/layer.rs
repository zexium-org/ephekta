use crate::gpu::Texture;
use crate::{ColorMeta, PlanarVideoFrame};

/// Blend mode, applied in linear working space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum Blend {
    #[default]
    Normal,
    Add,
    Screen,
    Multiply,
    Overlay,
    Lighten,
    Darken,
    /// Multiply destination alpha by source alpha.
    AlphaMask,
    /// Multiply destination alpha by source luma.
    LumaMask,
    /// Absolute difference of source and destination.
    Difference,
    /// Difference with lower contrast.
    Exclusion,
}

impl Blend {
    pub(crate) const fn code(self) -> u32 {
        match self {
            Self::Normal => 0,
            Self::Add => 1,
            Self::Screen => 2,
            Self::Multiply => 3,
            Self::Overlay => 4,
            Self::Lighten => 5,
            Self::Darken => 6,
            Self::AlphaMask => 7,
            Self::LumaMask => 8,
            Self::Difference => 9,
            Self::Exclusion => 10,
        }
    }
}

/// Source rectangle (pixels) shown by a layer. The cropped region is
/// the layer's natural size: at scale 1 it occupies exactly
/// `size` frame pixels, it is not stretched to the frame.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct CropRect {
    /// Top-left corner in source pixels.
    pub origin: [f32; 2],
    /// Extent in source pixels; must be positive and inside the source.
    pub size: [f32; 2],
}

impl CropRect {
    #[must_use]
    pub const fn new(origin: [f32; 2], size: [f32; 2]) -> Self {
        Self { origin, size }
    }
}

/// Layer placement in frame pixels.
///
/// The layer's natural size is its (cropped) source size. `scale`
/// multiplies that size, so identity places the source at its actual
/// pixel size with its top-left at the frame origin; a source smaller
/// than the frame no longer stretches to fill it. Use
/// [`Self::fit_contain`] / [`Self::fit_cover`] for aspect-preserving
/// frame fits.
///
/// `anchor` is a point in cropped-layer pixels (default the top-left
/// corner); `translate` is where that point lands in the frame, and
/// `rotation` (radians) rotates about it. A negative `scale` component
/// flips the layer about the anchor.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Transform {
    pub translate: [f32; 2],
    pub scale: [f32; 2],
    pub rotation: f32,
    pub anchor: [f32; 2],
    pub crop: Option<CropRect>,
}

impl Transform {
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            translate: [0.0, 0.0],
            scale: [1.0, 1.0],
            rotation: 0.0,
            anchor: [0.0, 0.0],
            crop: None,
        }
    }

    #[must_use]
    pub const fn with_anchor(mut self, anchor: [f32; 2]) -> Self {
        self.anchor = anchor;
        self
    }

    #[must_use]
    pub const fn with_crop(mut self, crop: CropRect) -> Self {
        self.crop = Some(crop);
        self
    }

    #[expect(clippy::cast_precision_loss)]
    /// Natural size centered in the frame. `layer_size` is the
    /// displayed (cropped) size in source pixels.
    #[must_use]
    pub fn centered(frame_size: [u32; 2], layer_size: [f32; 2]) -> Self {
        Self::identity()
            .with_anchor([layer_size[0] / 2.0, layer_size[1] / 2.0])
            .with_translate([frame_size[0] as f32 / 2.0, frame_size[1] as f32 / 2.0])
    }

    /// Aspect-preserving fit wholly inside the frame (letterbox).
    #[must_use]
    pub fn fit_contain(frame_size: [u32; 2], layer_size: [f32; 2]) -> Self {
        Self::fit(frame_size, layer_size, f32::min)
    }

    /// Aspect-preserving fit covering the whole frame (overflow cropped
    /// by the frame edge).
    #[must_use]
    pub fn fit_cover(frame_size: [u32; 2], layer_size: [f32; 2]) -> Self {
        Self::fit(frame_size, layer_size, f32::max)
    }

    #[expect(clippy::cast_precision_loss)]
    pub(crate) fn fit(
        frame_size: [u32; 2],
        layer_size: [f32; 2],
        pick: fn(f32, f32) -> f32,
    ) -> Self {
        let mut transform = Self::centered(frame_size, layer_size);
        if layer_size[0] > 0.0 && layer_size[1] > 0.0 {
            let scale = pick(
                frame_size[0] as f32 / layer_size[0],
                frame_size[1] as f32 / layer_size[1],
            );
            transform.scale = [scale, scale];
        }
        transform
    }

    #[must_use]
    pub const fn with_translate(mut self, translate: [f32; 2]) -> Self {
        self.translate = translate;
        self
    }

    /// Scale relative to natural size; a negative component flips
    /// the layer about the anchor.
    #[must_use]
    pub const fn with_scale(mut self, scale: [f32; 2]) -> Self {
        self.scale = scale;
        self
    }

    /// Rotation in radians about the anchor.
    #[must_use]
    pub const fn with_rotation(mut self, rotation: f32) -> Self {
        self.rotation = rotation;
        self
    }
}

impl Default for Transform {
    fn default() -> Self {
        Self::identity()
    }
}

/// Layer input: an RGBA texture or a planar video frame.
/// Plane layout follows ngpu's video module (NV12: R8 + Rg8,
/// YUV420P: R8 x3, P010: Rg8 + Rgba8 holding raw 16-bit codes).
#[derive(Clone, Copy)]
#[non_exhaustive]
pub enum LayerSource<'d, 'a> {
    Rgba(&'a Texture<'d>),
    /// Two-plane video (NV12 or P010).
    Video2(&'a PlanarVideoFrame<'d, 2>),
    /// Three-plane video (YUV420P).
    Video3(&'a PlanarVideoFrame<'d, 3>),
}

pub struct LayerRecord<'d> {
    pub(crate) planes: [Texture<'d>; 3],
    pub(crate) mode: u32,
    pub(crate) src_size: [u32; 2],
    pub(crate) meta: ColorMeta,
    pub(crate) transform: Transform,
    pub(crate) blend: Blend,
    pub(crate) opacity: f32,
}
