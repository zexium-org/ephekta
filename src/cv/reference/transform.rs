//! CPU reference for the slice-4 geometric transforms and
//! spatial filters. Mirrors the shader math: same inverse
//! matrices, sampling, border rules, kernel construction, and
//! structuring elements.
//!
//! Algorithms adapted from kornia-rs
//! (<https://github.com/kornia/kornia-rs>), licensed under the
//! Apache License, Version 2.0; see `NOTICE` in the repository
//! root.

use super::super::filter::{box_kernel, gaussian_kernel};
use super::super::warp::{invert_affine, invert_perspective};
use super::super::{BorderMode, Interpolation, MorphShape};

const fn reflect_101(index: i64, size: i64) -> i64 {
    if size <= 1 {
        return 0;
    }
    let period = 2 * size - 2;
    let m = index.rem_euclid(period);
    if m < size { m } else { period - m }
}

fn load_border(src: &[f32], size: [u32; 2], x: i64, y: i64, border: BorderMode, value: f32) -> f32 {
    let (cx, cy) = match border {
        BorderMode::Constant => {
            if x < 0 || y < 0 || x >= i64::from(size[0]) || y >= i64::from(size[1]) {
                return value;
            }
            (x, y)
        }
        BorderMode::Replicate => (
            x.clamp(0, i64::from(size[0]) - 1),
            y.clamp(0, i64::from(size[1]) - 1),
        ),
        BorderMode::Reflect101 => (
            reflect_101(x, i64::from(size[0])),
            reflect_101(y, i64::from(size[1])),
        ),
    };
    let index = usize::try_from(cy * i64::from(size[0]) + cx).unwrap_or(usize::MAX);
    src.get(index).copied().unwrap_or(0.0)
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "image sizes and coordinates fit f32/i64 at CV scales"
)]
fn sample_at(
    src: &[f32],
    size: [u32; 2],
    pos: [f32; 2],
    interpolation: Interpolation,
    border: BorderMode,
    value: f32,
) -> f32 {
    if border == BorderMode::Constant
        && !(pos[0] >= 0.0 && pos[0] < size[0] as f32 && pos[1] >= 0.0 && pos[1] < size[1] as f32)
    {
        return value;
    }
    match interpolation {
        Interpolation::Nearest => {
            let tap = |v: f32| {
                let rounded = (v.abs() + 0.5).floor();
                (if v < 0.0 { -rounded } else { rounded }) as i64
            };
            load_border(src, size, tap(pos[0]), tap(pos[1]), border, value)
        }
        Interpolation::Bilinear => {
            let base = [pos[0].floor(), pos[1].floor()];
            let frac = [pos[0] - base[0], pos[1] - base[1]];
            let (bx, by) = (base[0] as i64, base[1] as i64);
            let a = load_border(src, size, bx, by, border, value);
            let b = load_border(src, size, bx + 1, by, border, value);
            let c = load_border(src, size, bx, by + 1, border, value);
            let d = load_border(src, size, bx + 1, by + 1, border, value);
            let top = (b - a).mul_add(frac[0], a);
            let bottom = (d - c).mul_add(frac[0], c);
            (bottom - top).mul_add(frac[1], top)
        }
    }
}

/// Affine warp of a row-major gray image.
///
/// `matrix` is the forward 2x3 transform; a singular matrix
/// yields an all `border_value` image (the GPU entry point
/// rejects it instead). `src` must hold
/// `src_size[0] * src_size[1]` values.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "image sizes fit f32 at CV scales"
)]
pub fn warp_affine(
    src: &[f32],
    src_size: [u32; 2],
    dst_size: [u32; 2],
    matrix: [f32; 6],
    interpolation: Interpolation,
    border: BorderMode,
    border_value: f32,
) -> Vec<f32> {
    let Some(inv) = invert_affine(&matrix) else {
        return vec![border_value; (dst_size[0] * dst_size[1]) as usize];
    };
    let mut dst = Vec::with_capacity((dst_size[0] * dst_size[1]) as usize);
    for y in 0..dst_size[1] {
        for x in 0..dst_size[0] {
            let pos = [
                inv[0].mul_add(x as f32, inv[1].mul_add(y as f32, inv[2])),
                inv[3].mul_add(x as f32, inv[4].mul_add(y as f32, inv[5])),
            ];
            dst.push(sample_at(
                src,
                src_size,
                pos,
                interpolation,
                border,
                border_value,
            ));
        }
    }
    dst
}

/// Perspective warp of a row-major gray image. `matrix` is the
/// forward 3x3 homography; singular behaviour as
/// [`warp_affine`].
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "image sizes fit f32 at CV scales"
)]
pub fn warp_perspective(
    src: &[f32],
    src_size: [u32; 2],
    dst_size: [u32; 2],
    matrix: [f32; 9],
    interpolation: Interpolation,
    border: BorderMode,
    border_value: f32,
) -> Vec<f32> {
    let Some(inv) = invert_perspective(&matrix) else {
        return vec![border_value; (dst_size[0] * dst_size[1]) as usize];
    };
    let mut dst = Vec::with_capacity((dst_size[0] * dst_size[1]) as usize);
    for y in 0..dst_size[1] {
        for x in 0..dst_size[0] {
            let w = inv[6].mul_add(x as f32, inv[7].mul_add(y as f32, inv[8]));
            let pos = [
                inv[0].mul_add(x as f32, inv[1].mul_add(y as f32, inv[2])) / w,
                inv[3].mul_add(x as f32, inv[4].mul_add(y as f32, inv[5])) / w,
            ];
            dst.push(sample_at(
                src,
                src_size,
                pos,
                interpolation,
                border,
                border_value,
            ));
        }
    }
    dst
}

/// Generic remap of a row-major gray image: destination pixel
/// `i` samples `src` at `(map_x[i], map_y[i])`; the maps must
/// each hold `dst_size[0] * dst_size[1]` values.
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "source, two maps, sizes, and sampling options"
)]
pub fn remap(
    src: &[f32],
    src_size: [u32; 2],
    map_x: &[f32],
    map_y: &[f32],
    dst_size: [u32; 2],
    interpolation: Interpolation,
    border: BorderMode,
    border_value: f32,
) -> Vec<f32> {
    (0..(dst_size[0] * dst_size[1]) as usize)
        .map(|i| {
            let pos = [
                map_x.get(i).copied().unwrap_or(0.0),
                map_y.get(i).copied().unwrap_or(0.0),
            ];
            sample_at(src, src_size, pos, interpolation, border, border_value)
        })
        .collect()
}

/// Separable convolution of a row-major gray image: horizontal
/// `kernel_x` then vertical `kernel_y`, anchor `len / 2`.
#[must_use]
pub fn separable_filter(
    src: &[f32],
    size: [u32; 2],
    kernel_x: &[f32],
    kernel_y: &[f32],
    border: BorderMode,
    border_value: f32,
) -> Vec<f32> {
    let pass = |input: &[f32], kernel: &[f32], vertical: bool| {
        let anchor = i64::try_from(kernel.len() / 2).unwrap_or(0);
        let mut dst = Vec::with_capacity(input.len());
        for y in 0..size[1] {
            for x in 0..size[0] {
                let mut sum = 0.0f32;
                for (i, tap) in kernel.iter().enumerate() {
                    let offset = i64::try_from(i).unwrap_or(0) - anchor;
                    let (sx, sy) = if vertical {
                        (i64::from(x), i64::from(y) + offset)
                    } else {
                        (i64::from(x) + offset, i64::from(y))
                    };
                    sum = tap.mul_add(load_border(input, size, sx, sy, border, border_value), sum);
                }
                dst.push(sum);
            }
        }
        dst
    };
    pass(&pass(src, kernel_x, false), kernel_y, true)
}

/// Box blur of a row-major gray image, `(2 * radius + 1)^2`
/// uniform window.
#[must_use]
pub fn box_blur(
    src: &[f32],
    size: [u32; 2],
    radius: u32,
    border: BorderMode,
    border_value: f32,
) -> Vec<f32> {
    let kernel = box_kernel(radius);
    separable_filter(src, size, &kernel, &kernel, border, border_value)
}

/// Gaussian blur of a row-major gray image,
/// `(2 * radius + 1)^2` window, standard deviation `sigma`.
#[must_use]
pub fn gaussian_blur(
    src: &[f32],
    size: [u32; 2],
    radius: u32,
    sigma: f32,
    border: BorderMode,
    border_value: f32,
) -> Vec<f32> {
    let kernel = gaussian_kernel(radius, sigma);
    separable_filter(src, size, &kernel, &kernel, border, border_value)
}

/// Bilateral filter of a row-major gray image; sigmas in
/// gray-value units, as the GPU entry point.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "window offsets are small integers"
)]
pub fn bilateral_filter(
    src: &[f32],
    size: [u32; 2],
    radius: u32,
    sigma_color: f32,
    sigma_space: f32,
    border: BorderMode,
    border_value: f32,
) -> Vec<f32> {
    let radius = i64::from(radius);
    let inv_color = 1.0 / (2.0 * sigma_color * sigma_color);
    let inv_space = 1.0 / (2.0 * sigma_space * sigma_space);
    let mut dst = Vec::with_capacity(src.len());
    for y in 0..size[1] {
        for x in 0..size[0] {
            let center = load_border(src, size, i64::from(x), i64::from(y), border, border_value);
            let (mut sum, mut weight_sum) = (0.0f32, 0.0f32);
            for dy in -radius..=radius {
                for dx in -radius..=radius {
                    let v = load_border(
                        src,
                        size,
                        i64::from(x) + dx,
                        i64::from(y) + dy,
                        border,
                        border_value,
                    );
                    let diff = v - center;
                    let dist2 = (dx * dx + dy * dy) as f32;
                    let w = (-dist2.mul_add(inv_space, diff * diff * inv_color)).exp();
                    sum = w.mul_add(v, sum);
                    weight_sum += w;
                }
            }
            dst.push(sum / weight_sum);
        }
    }
    dst
}

/// Median blur of a row-major gray image; `kernel_size` is 3
/// or 5. NaN taps order above every value.
#[must_use]
pub fn median_blur(
    src: &[f32],
    size: [u32; 2],
    kernel_size: u32,
    border: BorderMode,
    border_value: f32,
) -> Vec<f32> {
    let radius = i64::from(kernel_size / 2);
    let mut dst = Vec::with_capacity(src.len());
    for y in 0..size[1] {
        for x in 0..size[0] {
            let mut values = Vec::new();
            for dy in -radius..=radius {
                for dx in -radius..=radius {
                    values.push(load_border(
                        src,
                        size,
                        i64::from(x) + dx,
                        i64::from(y) + dy,
                        border,
                        border_value,
                    ));
                }
            }
            values.sort_by(f32::total_cmp);
            dst.push(values.get(values.len() / 2).copied().unwrap_or(0.0));
        }
    }
    dst
}

fn in_element(dx: i64, dy: i64, radius: u32, shape: MorphShape) -> bool {
    match shape {
        MorphShape::Box => true,
        MorphShape::Cross => dx == 0 || dy == 0,
        MorphShape::Ellipse => {
            if radius == 0 {
                return true;
            }
            #[expect(
                clippy::cast_precision_loss,
                reason = "radius and offsets are small integers"
            )]
            let (r, dy_f) = (f64::from(radius), dy as f64);
            let half = (r * (1.0 - dy_f * dy_f / (r * r)).max(0.0).sqrt()).round_ties_even();
            #[expect(clippy::cast_precision_loss, reason = "offsets are small integers")]
            let inside = (dx as f64).abs() <= half;
            inside
        }
    }
}

fn morphology(
    src: &[f32],
    size: [u32; 2],
    radius: u32,
    shape: MorphShape,
    erode: bool,
    border: BorderMode,
    border_value: f32,
) -> Vec<f32> {
    let radius_i = i64::from(radius);
    let mut dst = Vec::with_capacity(src.len());
    for y in 0..size[1] {
        for x in 0..size[0] {
            let mut best = if erode {
                f32::INFINITY
            } else {
                f32::NEG_INFINITY
            };
            for dy in -radius_i..=radius_i {
                for dx in -radius_i..=radius_i {
                    if !in_element(dx, dy, radius, shape) {
                        continue;
                    }
                    let v = load_border(
                        src,
                        size,
                        i64::from(x) + dx,
                        i64::from(y) + dy,
                        border,
                        border_value,
                    );
                    best = if erode { best.min(v) } else { best.max(v) };
                }
            }
            dst.push(best);
        }
    }
    dst
}

/// Morphological dilation of a row-major gray image.
#[must_use]
pub fn dilate(
    src: &[f32],
    size: [u32; 2],
    radius: u32,
    shape: MorphShape,
    border: BorderMode,
    border_value: f32,
) -> Vec<f32> {
    morphology(src, size, radius, shape, false, border, border_value)
}

/// Morphological erosion of a row-major gray image.
#[must_use]
pub fn erode(
    src: &[f32],
    size: [u32; 2],
    radius: u32,
    shape: MorphShape,
    border: BorderMode,
    border_value: f32,
) -> Vec<f32> {
    morphology(src, size, radius, shape, true, border, border_value)
}

/// Morphological opening: erosion then dilation.
#[must_use]
pub fn morph_open(
    src: &[f32],
    size: [u32; 2],
    radius: u32,
    shape: MorphShape,
    border: BorderMode,
    border_value: f32,
) -> Vec<f32> {
    dilate(
        &erode(src, size, radius, shape, border, border_value),
        size,
        radius,
        shape,
        border,
        border_value,
    )
}

/// Morphological closing: dilation then erosion.
#[must_use]
pub fn morph_close(
    src: &[f32],
    size: [u32; 2],
    radius: u32,
    shape: MorphShape,
    border: BorderMode,
    border_value: f32,
) -> Vec<f32> {
    erode(
        &dilate(src, size, radius, shape, border, border_value),
        size,
        radius,
        shape,
        border,
        border_value,
    )
}
