//! Layer placement, SDF, and OIT resolve mirrors.

use crate::{CropRect, Transform};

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
