//! CPU reference for the slice-8 region kernels: integral
//! image, Euclidean distance transform, and
//! connected-component labeling. Mirrors the shader math
//! (same addition order, envelope transform, and
//! numbering).
//!
//! Algorithms adapted from kornia-rs
//! (<https://github.com/kornia/kornia-rs>), Apache-2.0; see
//! `NOTICE` in the repository root.

#![expect(
    clippy::indexing_slicing,
    reason = "indices are bounded by construction (envelope and label ranges checked by the algorithm)"
)]
#![expect(
    clippy::suboptimal_flops,
    reason = "plain mul/add mirrors the shader arithmetic; fma contraction would change rounding"
)]
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "image sizes and indices fit the target types at CV scales"
)]
#![expect(
    clippy::many_single_char_names,
    reason = "envelope variables follow Felzenszwalb-Huttenlocher and kornia naming"
)]

use super::super::{ConnectedComponents, Connectivity};

/// Inclusive summed-area table of a row-major gray image.
///
/// Same size out: kornia-imgproc's two-pass form (per-row
/// prefix, then column sweep `I(x, y) = I(x, y - 1) +
/// R(x, y)`). `src` must hold `size[0] * size[1]` values.
#[must_use]
pub fn integral_image(src: &[f32], size: [u32; 2]) -> Vec<f32> {
    let (w, h) = (size[0] as usize, size[1] as usize);
    let mut dst = vec![0.0f32; w * h];
    for y in 0..h {
        let mut sum = 0.0f32;
        for x in 0..w {
            sum += src.get(y * w + x).copied().unwrap_or(0.0);
            if let Some(slot) = dst.get_mut(y * w + x) {
                *slot = sum;
            }
        }
    }
    for x in 0..w {
        let mut sum = 0.0f32;
        for y in 0..h {
            sum += dst.get(y * w + x).copied().unwrap_or(0.0);
            if let Some(slot) = dst.get_mut(y * w + x) {
                *slot = sum;
            }
        }
    }
    dst
}

/// Sum of the inclusive box `x0..=x1, y0..=y1` read from
/// an integral table built by [`integral_image`].
#[must_use]
pub fn integral_box_sum(table: &[f32], size: [u32; 2], x0: u32, y0: u32, x1: u32, y1: u32) -> f32 {
    let at = |x: i64, y: i64| -> f32 {
        if x < 0 || y < 0 {
            return 0.0;
        }
        let index = usize::try_from(y * i64::from(size[0]) + x).unwrap_or(usize::MAX);
        table.get(index).copied().unwrap_or(0.0)
    };
    let (x0, y0, x1, y1) = (i64::from(x0), i64::from(y0), i64::from(x1), i64::from(y1));
    at(x1, y1) - at(x0 - 1, y1) - at(x1, y0 - 1) + at(x0 - 1, y0 - 1)
}

/// Squared background distance before the transform, as in
/// kornia-imgproc: finite, so differences stay finite.
const EDT_INF: f64 = 1e20;

/// One Felzenszwalb-Huttenlocher 1D squared-distance
/// transform, in f64 as kornia runs it.
#[expect(
    clippy::cast_precision_loss,
    reason = "indices fit f64 exactly at image scales"
)]
#[expect(
    clippy::while_float,
    reason = "envelope boundary walk, as in kornia; z ends at +inf so it terminates"
)]
fn edt_1d(f: &[f64]) -> Vec<f64> {
    let n = f.len();
    let mut d = vec![0.0f64; n];
    if n == 0 {
        return d;
    }
    let mut v = vec![0usize; n];
    let mut z = vec![0.0f64; n + 1];
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    for q in 1..n {
        loop {
            let r = v[k];
            let numerator = (f[q] - f[r]) + (q as f64 - r as f64) * (q as f64 + r as f64);
            let s = numerator / (2.0 * (q as f64 - r as f64));
            if s <= z[k] {
                if k == 0 {
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f64::INFINITY;
                break;
            }
        }
    }
    k = 0;
    for (q, slot) in d.iter_mut().enumerate() {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let r = v[k];
        let dist = q as f64 - r as f64;
        *slot = dist * dist + f[r];
    }
    d
}

/// Euclidean distance transform of a binary image.
///
/// Foreground is value > 0; each pixel holds the distance
/// to the nearest foreground pixel, 1e10 everywhere when
/// there is none. `src` must hold `size[0] * size[1]`
/// values.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "distances and 1e10 fit f32 at the documented precision"
)]
pub fn distance_transform(src: &[f32], size: [u32; 2]) -> Vec<f32> {
    let (w, h) = (size[0] as usize, size[1] as usize);
    // Row pass: squared distances stored as f32 between
    // passes, as kornia stores them.
    let mut grid = vec![0.0f32; w * h];
    for y in 0..h {
        let f: Vec<f64> = (0..w)
            .map(|x| {
                if src.get(y * w + x).copied().unwrap_or(0.0) > 0.0 {
                    0.0
                } else {
                    EDT_INF
                }
            })
            .collect();
        for (x, value) in edt_1d(&f).into_iter().enumerate() {
            if let Some(slot) = grid.get_mut(y * w + x) {
                *slot = value as f32;
            }
        }
    }
    // Column pass with the square root.
    let mut dst = vec![0.0f32; w * h];
    for x in 0..w {
        let f: Vec<f64> = (0..h)
            .map(|y| f64::from(grid.get(y * w + x).copied().unwrap_or(0.0)))
            .collect();
        for (y, value) in edt_1d(&f).into_iter().enumerate() {
            if let Some(slot) = dst.get_mut(y * w + x) {
                *slot = value.sqrt() as f32;
            }
        }
    }
    dst
}

/// Union-find root with path halving.
const fn find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let p = parent[x as usize];
        parent[x as usize] = parent[p as usize];
        x = parent[x as usize];
    }
    x
}

/// Connected-component labeling of the nonzero pixels.
///
/// NaN is background; 0 = background, components numbered
/// 1..N in raster order of first appearance. Min-index
/// union-find, as kornia's CPU path. `src` must hold
/// `size[0] * size[1]` values.
#[must_use]
pub fn connected_components(
    src: &[f32],
    size: [u32; 2],
    connectivity: Connectivity,
) -> ConnectedComponents {
    let (w, h) = (size[0] as usize, size[1] as usize);
    let foreground = |index: usize| {
        let v = src.get(index).copied().unwrap_or(0.0);
        v != 0.0 && !v.is_nan()
    };
    let mut parent: Vec<u32> = (0..(w * h) as u32).collect();
    let neighbours: &[(i64, i64)] = match connectivity {
        Connectivity::Four => &[(-1, 0), (0, -1)],
        Connectivity::Eight => &[(-1, -1), (0, -1), (1, -1), (-1, 0)],
    };
    for y in 0..h {
        for x in 0..w {
            let index = y * w + x;
            if !foreground(index) {
                continue;
            }
            for &(dx, dy) in neighbours {
                let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                    continue;
                }
                let other = ny as usize * w + nx as usize;
                if !foreground(other) {
                    continue;
                }
                let (ra, rb) = (
                    find(&mut parent, index as u32),
                    find(&mut parent, other as u32),
                );
                if ra < rb {
                    parent[rb as usize] = ra;
                } else if rb < ra {
                    parent[ra as usize] = rb;
                }
            }
        }
    }
    // Canonical label is the component minimum index + 1;
    // renumber in raster order of first appearance.
    let mut map = vec![0u32; w * h + 1];
    let mut count = 0u32;
    let mut labels = vec![0u32; w * h];
    for (index, label) in labels.iter_mut().enumerate() {
        if !foreground(index) {
            continue;
        }
        let root = find(&mut parent, index as u32) + 1;
        let slot = &mut map[root as usize];
        if *slot == 0 {
            count += 1;
            *slot = count;
        }
        *label = *slot;
    }
    ConnectedComponents {
        labels,
        count,
        size,
    }
}
