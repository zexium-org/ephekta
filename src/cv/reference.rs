//! CPU reference implementations of the CV kernels.
//!
//! GPU tests compare against these; they mirror the shader math
//! (same weights, same sampling convention, same edge handling,
//! same suppression and tie-breaking rules).
//!
//! Algorithms adapted from kornia-rs
//! (<https://github.com/kornia/kornia-rs>), licensed under the
//! Apache License, Version 2.0; see `NOTICE` in the repository
//! root.

use super::{DetectParams, KeyPoint};

/// BT.601 luma of row-major RGBA pixels.
#[must_use]
pub fn gray(pixels: &[[f32; 4]]) -> Vec<f32> {
    pixels
        .iter()
        .map(|px| 0.299f32.mul_add(px[0], 0.587f32.mul_add(px[1], 0.114 * px[2])))
        .collect()
}

fn at(src: &[f32], size: [u32; 2], x: i64, y: i64) -> f32 {
    let cx = x.clamp(0, i64::from(size[0]) - 1);
    let cy = y.clamp(0, i64::from(size[1]) - 1);
    let index = usize::try_from(cy * i64::from(size[0]) + cx).unwrap_or(usize::MAX);
    src.get(index).copied().unwrap_or(0.0)
}

/// Half-pixel bilinear resize of a row-major gray image.
/// `src` must hold `src_size[0] * src_size[1]` values.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "image sizes and coordinates fit f64/f32 exactly at CV scales"
)]
pub fn resize_bilinear(src: &[f32], src_size: [u32; 2], dst_size: [u32; 2]) -> Vec<f32> {
    let mut dst = Vec::with_capacity((dst_size[0] * dst_size[1]) as usize);
    for y in 0..dst_size[1] {
        for x in 0..dst_size[0] {
            let sx = ((f64::from(x) + 0.5) * f64::from(src_size[0]) / f64::from(dst_size[0]) - 0.5)
                .clamp(0.0, f64::from(src_size[0]) - 1.0);
            let sy = ((f64::from(y) + 0.5) * f64::from(src_size[1]) / f64::from(dst_size[1]) - 0.5)
                .clamp(0.0, f64::from(src_size[1]) - 1.0);
            let (x0, y0) = (sx.floor() as i64, sy.floor() as i64);
            let (fx, fy) = ((sx - x0 as f64) as f32, (sy - y0 as f64) as f32);
            let a = at(src, src_size, x0, y0);
            let b = at(src, src_size, x0 + 1, y0);
            let c = at(src, src_size, x0, y0 + 1);
            let d = at(src, src_size, x0 + 1, y0 + 1);
            dst.push(f32::mul_add(
                (d - c).mul_add(fx, c) - (b - a).mul_add(fx, a),
                fy,
                (b - a).mul_add(fx, a),
            ));
        }
    }
    dst
}

const fn reflect_101(index: i64, size: i64) -> i64 {
    if size <= 1 {
        return 0;
    }
    let period = 2 * size - 2;
    let m = index.rem_euclid(period);
    if m < size { m } else { period - m }
}

/// One 1-4-6-4-1 pyramid step with reflect-101 edges.
/// Returns the row-major output and its size,
/// `ceil(size / 2)` per axis. `src` must hold
/// `size[0] * size[1]` values.
#[must_use]
pub fn pyr_down(src: &[f32], size: [u32; 2]) -> (Vec<f32>, [u32; 2]) {
    const W: [f32; 5] = [1.0, 4.0, 6.0, 4.0, 1.0];
    let dst_size = [size[0].div_ceil(2), size[1].div_ceil(2)];
    let mut dst = Vec::with_capacity((dst_size[0] * dst_size[1]) as usize);
    for y in 0..dst_size[1] {
        for x in 0..dst_size[0] {
            let mut sum = 0.0f32;
            for (j, wy) in W.iter().enumerate() {
                let sy = reflect_101(
                    2 * i64::from(y) + i64::try_from(j).unwrap_or(0) - 2,
                    i64::from(size[1]),
                );
                let mut row = 0.0f32;
                for (i, wx) in W.iter().enumerate() {
                    let sx = reflect_101(
                        2 * i64::from(x) + i64::try_from(i).unwrap_or(0) - 2,
                        i64::from(size[0]),
                    );
                    row += wx * at(src, size, sx, sy);
                }
                sum += wy * row;
            }
            dst.push(sum / 256.0);
        }
    }
    (dst, dst_size)
}

/// FAST ring offsets (dx, dy), the 16-pixel Bresenham circle of
/// radius 3 in kornia-imgproc order.
const FAST_RING: [[i64; 2]; 16] = [
    [3, 0],
    [3, 1],
    [2, 2],
    [1, 3],
    [0, 3],
    [-1, 3],
    [-2, 2],
    [-3, 1],
    [-3, 0],
    [-3, -1],
    [-2, -2],
    [-1, -3],
    [0, -3],
    [1, -3],
    [2, -2],
    [3, -1],
];

/// FAST corner response of a row-major gray image.
///
/// Zero within 3 pixels of the border, zero unless at least
/// `arc_length`
/// consecutive ring pixels are all brighter than
/// `center + threshold` or all darker than `center - threshold`,
/// else the sum of absolute ring differences. `src` must hold
/// `size[0] * size[1]` values.
#[must_use]
pub fn fast_response(src: &[f32], size: [u32; 2], threshold: f32, arc_length: u32) -> Vec<f32> {
    let mut dst = vec![0.0f32; (size[0] * size[1]) as usize];
    if size[0] < 7 || size[1] < 7 {
        return dst;
    }
    for y in 3..size[1] - 3 {
        for x in 3..size[0] - 3 {
            let center = at(src, size, i64::from(x), i64::from(y));
            let mut ring = [0.0f32; 16];
            let mut sum = 0.0f32;
            for (slot, [dx, dy]) in ring.iter_mut().zip(FAST_RING) {
                *slot = at(src, size, i64::from(x) + dx, i64::from(y) + dy);
                sum += (*slot - center).abs();
            }
            let arc_passes = |brighter: bool| {
                let mut run = 0u32;
                (0..15 + arc_length).any(|l| {
                    let v = ring.get((l % 16) as usize).copied().unwrap_or(0.0);
                    let pass = if brighter {
                        v > center + threshold
                    } else {
                        v < center - threshold
                    };
                    run = if pass { run + 1 } else { 0 };
                    run >= arc_length
                })
            };
            if (arc_passes(true) || arc_passes(false))
                && let Some(slot) = dst.get_mut((y * size[0] + x) as usize)
            {
                *slot = sum;
            }
        }
    }
    dst
}

fn tensor_at(src: &[f32], size: [u32; 2], x: i64, y: i64) -> [f32; 3] {
    if x < 1 || y < 1 || x >= i64::from(size[0]) - 1 || y >= i64::from(size[1]) - 1 {
        return [0.0; 3];
    }
    let v = |dx: i64, dy: i64| at(src, size, x + dx, y + dy);
    let dx = (2.0f32.mul_add(v(1, 0), v(1, -1) + v(1, 1))
        - 2.0f32.mul_add(v(-1, 0), v(-1, -1) + v(-1, 1)))
        * 0.125;
    let dy = (2.0f32.mul_add(v(0, 1), v(-1, 1) + v(1, 1))
        - 2.0f32.mul_add(v(0, -1), v(-1, -1) + v(1, -1)))
        * 0.125;
    [dx * dx, dy * dy, dx * dy]
}

/// Harris corner response of a row-major gray image.
///
/// Sobel gradients scaled by 1/8, 3x3 structure-tensor box
/// sum, then `max(0, det - k * trace^2)`. Zero on the
/// 1-pixel border.
/// `src` must hold `size[0] * size[1]` values.
#[must_use]
pub fn harris_response(src: &[f32], size: [u32; 2], k: f32) -> Vec<f32> {
    let mut dst = vec![0.0f32; (size[0] * size[1]) as usize];
    if size[0] < 3 || size[1] < 3 {
        return dst;
    }
    for y in 1..size[1] - 1 {
        for x in 1..size[0] - 1 {
            let mut m = [0.0f32; 3];
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let t = tensor_at(src, size, i64::from(x) + dx, i64::from(y) + dy);
                    for (acc, add) in m.iter_mut().zip(t) {
                        *acc += add;
                    }
                }
            }
            let det = m[0].mul_add(m[1], -(m[2] * m[2]));
            let trace = m[0] + m[1];
            if let Some(slot) = dst.get_mut((y * size[0] + x) as usize) {
                *slot = k.mul_add(-(trace * trace), det).max(0.0);
            }
        }
    }
    dst
}

/// Non-maximum suppression plus top-k selection.
///
/// Mirrors [`crate::Ephekta::cv_detect_points`] over a row-major
/// response map:
/// a pixel is kept when its response exceeds
/// `params.threshold` and is the strict maximum of its
/// `(2 * radius + 1)^2` neighbourhood (plateau ties resolve to
/// the lowest raster index, out-of-image neighbours never
/// suppress). Kept points are sorted by response descending,
/// then row, then column, and truncated to `params.max_points`.
/// `response` must hold `size[0] * size[1]` values.
#[must_use]
#[expect(
    clippy::float_cmp,
    reason = "plateau ties are exact by definition, matching the shader"
)]
pub fn detect(response: &[f32], size: [u32; 2], params: &DetectParams) -> Vec<KeyPoint> {
    let radius = i64::from(params.radius);
    let mut points = Vec::new();
    for y in 0..size[1] {
        for x in 0..size[0] {
            let index = y * size[0] + x;
            let value = response.get(index as usize).copied().unwrap_or(0.0);
            if value.is_nan() || value <= params.threshold {
                continue;
            }
            let suppressed = (-radius..=radius).any(|dy| {
                (-radius..=radius).any(|dx| {
                    if dx == 0 && dy == 0 {
                        return false;
                    }
                    let (nx, ny) = (i64::from(x) + dx, i64::from(y) + dy);
                    if nx < 0 || ny < 0 || nx >= i64::from(size[0]) || ny >= i64::from(size[1]) {
                        return false;
                    }
                    let other_index =
                        u32::try_from(ny * i64::from(size[0]) + nx).unwrap_or(u32::MAX);
                    let other = response.get(other_index as usize).copied().unwrap_or(0.0);
                    other > value || (other == value && other_index < index)
                })
            });
            if !suppressed {
                points.push(KeyPoint {
                    x,
                    y,
                    response: value,
                });
            }
        }
    }
    sort_points(&mut points);
    points.truncate(params.max_points as usize);
    points
}

/// The top-k ordering shared by the GPU and reference detection
/// paths: response descending, then row, then column.
pub(crate) fn sort_points(points: &mut [KeyPoint]) {
    points.sort_by(|a, b| {
        b.response
            .total_cmp(&a.response)
            .then(a.y.cmp(&b.y))
            .then(a.x.cmp(&b.x))
    });
}
