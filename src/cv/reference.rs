//! CPU reference implementations of the CV kernels. GPU tests
//! compare against these; they mirror the shader math (same
//! weights, sampling, edge handling, and tie-breaking).
//!
//! Algorithms adapted from kornia-rs
//! (<https://github.com/kornia/kornia-rs>), Apache-2.0; see
//! `NOTICE` in the repository root.

mod depth_tsdf;
pub(crate) mod enhance;
mod region;
mod sift;
mod transform;

pub use depth_tsdf::{
    TsdfGrid, depth_flying_pixel_mask, depth_invalidate, tsdf_integrate, tsdf_raycast,
};
pub use enhance::{canny, clahe, equalize_hist, histogram, quantize_level};
pub use region::{connected_components, distance_transform, integral_box_sum, integral_image};
pub use sift::{SiftOctaveCpu, sift_detect_and_compute, sift_match, sift_pyramid};
pub use transform::{
    bilateral_filter, box_blur, dilate, erode, gaussian_blur, median_blur, morph_close, morph_open,
    remap, separable_filter, warp_affine, warp_perspective,
};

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

/// Bilinear sample with clamped edges; pixel centers sit at
/// integer coordinates. `src` must hold `size[0] * size[1]`
/// values.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "image sizes and clamped coordinates fit f32/u32 at CV scales"
)]
fn sample_bilinear(src: &[f32], size: [u32; 2], pos: [f32; 2]) -> f32 {
    let clamped_x = pos[0].clamp(0.0, size[0] as f32 - 1.0);
    let clamped_y = pos[1].clamp(0.0, size[1] as f32 - 1.0);
    let (floor_x, floor_y) = (clamped_x.floor(), clamped_y.floor());
    let (frac_x, frac_y) = (clamped_x - floor_x, clamped_y - floor_y);
    let (index_x, index_y) = (floor_x as u32, floor_y as u32);
    let high_x = (index_x + 1).min(size[0] - 1);
    let high_y = (index_y + 1).min(size[1] - 1);
    let top_left = at(src, size, i64::from(index_x), i64::from(index_y));
    let top_right = at(src, size, i64::from(high_x), i64::from(index_y));
    let bottom_left = at(src, size, i64::from(index_x), i64::from(high_y));
    let bottom_right = at(src, size, i64::from(high_x), i64::from(high_y));
    let top = (top_right - top_left).mul_add(frac_x, top_left);
    let bottom = (bottom_right - bottom_left).mul_add(frac_x, bottom_left);
    (bottom - top).mul_add(frac_y, top)
}

/// Normalized Scharr gradient at a fractional position: the 3x3
/// stencil taps are bilinear samples, as in the shader.
fn scharr_at(src: &[f32], size: [u32; 2], pos: [f32; 2]) -> [f32; 2] {
    let tap = |dx: f32, dy: f32| sample_bilinear(src, size, [pos[0] + dx, pos[1] + dy]);
    let (nw, north, ne) = (tap(-1.0, -1.0), tap(0.0, -1.0), tap(1.0, -1.0));
    let (west, east) = (tap(-1.0, 0.0), tap(1.0, 0.0));
    let (sw, south, se) = (tap(-1.0, 1.0), tap(0.0, 1.0), tap(1.0, 1.0));
    [
        f32::mul_add(east, 0.3125, (ne + se) * 0.09375)
            - f32::mul_add(west, 0.3125, (nw + sw) * 0.09375),
        f32::mul_add(south, 0.3125, (sw + se) * 0.09375)
            - f32::mul_add(north, 0.3125, (nw + ne) * 0.09375),
    ]
}

/// One pyramid level of the reference tracker. Returns the
/// refined guess and whether the track is still alive; on the
/// base level also the mean absolute patch error.
#[expect(
    clippy::cast_precision_loss,
    reason = "window offsets and level counts are small integers"
)]
fn track_level(
    prev_level: &[f32],
    next_level: &[f32],
    level_size: [u32; 2],
    center: [f32; 2],
    guess: [f32; 2],
    level: u32,
    params: &super::TrackParams,
) -> ([f32; 2], bool, f32) {
    let radius = i64::from(params.radius);
    let window_pixels = ((2 * radius + 1) * (2 * radius + 1)) as f32;
    let inside = |pos: [f32; 2]| {
        pos[0] >= 0.0
            && pos[1] >= 0.0
            && pos[0] < level_size[0] as f32
            && pos[1] < level_size[1] as f32
    };
    if !inside(center) || !inside(guess) {
        return (guess, false, 0.0);
    }
    let offsets: Vec<[f32; 2]> = (-radius..=radius)
        .flat_map(|wy| (-radius..=radius).map(move |wx| [wx as f32, wy as f32]))
        .collect();
    let mut patch = Vec::with_capacity(offsets.len());
    let mut grads = Vec::with_capacity(offsets.len());
    let (mut sxx, mut sxy, mut syy) = (0.0f32, 0.0f32, 0.0f32);
    for offset in &offsets {
        let pos = [center[0] + offset[0], center[1] + offset[1]];
        patch.push(sample_bilinear(prev_level, level_size, pos));
        let grad = scharr_at(prev_level, level_size, pos);
        grads.push(grad);
        sxx = grad[0].mul_add(grad[0], sxx);
        sxy = grad[0].mul_add(grad[1], sxy);
        syy = grad[1].mul_add(grad[1], syy);
    }
    let det = sxx.mul_add(syy, -(sxy * sxy));
    let trace = sxx + syy;
    let delta = sxx - syy;
    let lambda_min = (trace - f32::mul_add(4.0 * sxy, sxy, delta * delta).sqrt()) * 0.5;
    if det.abs() < 1e-7 || lambda_min / window_pixels < params.min_eigen_threshold {
        return (guess, false, 0.0);
    }
    let inv_det = 1.0 / det;
    let mut guess = guess;
    for _ in 0..params.max_iterations {
        let (mut rhs_x, mut rhs_y) = (0.0f32, 0.0f32);
        for ((offset, patch_value), grad) in offsets.iter().zip(&patch).zip(&grads) {
            let pos = [guess[0] + offset[0], guess[1] + offset[1]];
            let diff = sample_bilinear(next_level, level_size, pos) - patch_value;
            rhs_x = (-grad[0]).mul_add(diff, rhs_x);
            rhs_y = (-grad[1]).mul_add(diff, rhs_y);
        }
        let step = [
            syy.mul_add(rhs_x, -(sxy * rhs_y)) * inv_det,
            sxx.mul_add(rhs_y, -(sxy * rhs_x)) * inv_det,
        ];
        guess = [guess[0] + step[0], guess[1] + step[1]];
        if step[0].hypot(step[1]) < params.epsilon {
            break;
        }
        if !inside(guess) {
            return (guess, false, 0.0);
        }
    }
    let error = if level == 0 {
        let sum: f32 = offsets
            .iter()
            .zip(&patch)
            .map(|(offset, patch_value)| {
                let pos = [guess[0] + offset[0], guess[1] + offset[1]];
                (sample_bilinear(next_level, level_size, pos) - patch_value).abs()
            })
            .sum();
        sum / window_pixels
    } else {
        0.0
    };
    (guess, true, error)
}

/// Pyramidal Lucas-Kanade point tracking over row-major gray
/// images.
///
/// Mirrors [`crate::Ephekta::cv_track_points`]: same pyramid
/// levels, window, Scharr gradients, minimum-eigenvalue
/// rejection, Gauss-Newton iterations, and error definition.
/// `prev` and `next` must each hold `size[0] * size[1]` values.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "level counts are small integers"
)]
pub fn track_points(
    prev: &[f32],
    next: &[f32],
    size: [u32; 2],
    points: &[[f32; 2]],
    params: &super::TrackParams,
) -> Vec<super::TrackedPoint> {
    let levels = super::track::usable_levels(size, params);
    let build = |src: &[f32]| {
        let mut pyramid = vec![(src.to_vec(), size)];
        while u32::try_from(pyramid.len()).unwrap_or(u32::MAX) < levels {
            let Some((last, last_size)) = pyramid.last() else {
                break;
            };
            pyramid.push(pyr_down(last, *last_size));
        }
        pyramid
    };
    let prev_pyr = build(prev);
    let next_pyr = build(next);

    points
        .iter()
        .map(|point| {
            let coarse_scale = 1.0 / (1u32 << (levels - 1)) as f32;
            let mut guess = [point[0] * coarse_scale, point[1] * coarse_scale];
            let mut status = true;
            let mut error = 0.0f32;
            for level in (0..levels).rev() {
                if level + 1 < levels {
                    guess = [guess[0] * 2.0, guess[1] * 2.0];
                }
                if !status {
                    continue;
                }
                let Some((prev_level, level_size)) = prev_pyr.get(level as usize) else {
                    status = false;
                    continue;
                };
                let Some((next_level, _)) = next_pyr.get(level as usize) else {
                    status = false;
                    continue;
                };
                let scale = 1.0 / (1u32 << level) as f32;
                let center = [point[0] * scale, point[1] * scale];
                let (refined, alive, level_error) = track_level(
                    prev_level,
                    next_level,
                    *level_size,
                    center,
                    guess,
                    level,
                    params,
                );
                guess = refined;
                status = alive;
                error = level_error;
            }
            super::TrackedPoint {
                position: guess,
                status,
                error,
            }
        })
        .collect()
}
