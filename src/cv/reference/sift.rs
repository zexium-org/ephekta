//! CPU reference for SIFT (slice 7): scale-space pyramid,
//! extrema detection with quadratic refinement, orientation
//! assignment, descriptors, and brute-force matching,
//! mirroring `cv_sift.slang` / `cv_sift_match.slang`.
//!
//! The algorithm follows kornia-imgproc's `features::sift`;
//! see the parent module docs for the differences (first
//! octave at input resolution, gray-unit contrast).
//! Adapted from kornia-rs
//! (<https://github.com/kornia/kornia-rs>), licensed under
//! the Apache License, Version 2.0; see `NOTICE` in the
//! repository root.

#![expect(
    clippy::indexing_slicing,
    reason = "indices are bounded by construction (border, layer, and bin ranges checked by the algorithm)"
)]
#![expect(
    clippy::suboptimal_flops,
    reason = "plain mul/add mirrors the shader arithmetic; fma contraction would change rounding"
)]
#![expect(
    clippy::suspicious_operation_groupings,
    reason = "Hessian cofactor groupings mirror the shader and kornia"
)]
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "coordinates, layers, and bins are small exact values"
)]
#![expect(clippy::imprecise_flops, reason = "hypot/exp2 forms mirror the shader")]
#![expect(
    clippy::expect_used,
    reason = "pyramid construction guarantees the layer exists"
)]
#![expect(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "negated form rejects NaN, as kornia"
)]

use super::super::BorderMode;
use super::super::sift::{
    Candidate, IMG_BORDER, SIFT_DESCRIPTOR_LEN, SiftKeypoint, SiftMatch, SiftParams,
    gaussian_kernel, incremental_sigma,
};
use super::separable_filter;

mod descriptor;

use descriptor::{descriptor, orientations};

/// One octave of the CPU scale space.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SiftOctaveCpu {
    pub size: [u32; 2],
    pub gaussian: Vec<Vec<f32>>,
    pub dog: Vec<Vec<f32>>,
}

/// Gaussian/DoG scale space of a row-major gray image.
/// `src` must hold `size[0] * size[1]` values; invalid
/// parameters yield an empty pyramid.
#[must_use]
pub fn sift_pyramid(src: &[f32], size: [u32; 2], params: &SiftParams) -> Vec<SiftOctaveCpu> {
    if params.validate().is_err() || size[0] == 0 || size[1] == 0 {
        return Vec::new();
    }
    let octaves = params.octave_count(size);
    let mut result = Vec::new();
    let mut base = src.to_vec();
    let mut base_size = size;
    for octave in 0..octaves {
        let built = sift_octave(&base, base_size, params);
        if octave + 1 < octaves {
            let seed = &built.gaussian[params.layers as usize];
            let next_size = [base_size[0].div_ceil(2), base_size[1].div_ceil(2)];
            let mut next = Vec::with_capacity((next_size[0] * next_size[1]) as usize);
            for y in 0..next_size[1] {
                for x in 0..next_size[0] {
                    next.push(seed[((2 * y) * base_size[0] + 2 * x) as usize]);
                }
            }
            base = next;
            base_size = next_size;
        }
        result.push(built);
    }
    result
}

fn sift_octave(base: &[f32], size: [u32; 2], params: &SiftParams) -> SiftOctaveCpu {
    let mut gaussian = Vec::new();
    let kernel = gaussian_kernel(incremental_sigma(params, 0));
    gaussian.push(separable_filter(
        base,
        size,
        &kernel,
        &kernel,
        BorderMode::Reflect101,
        0.0,
    ));
    for layer in 1..=params.layers + 2 {
        let kernel = gaussian_kernel(incremental_sigma(params, layer));
        let prev = gaussian.last().expect("gaussian layer");
        gaussian.push(separable_filter(
            prev,
            size,
            &kernel,
            &kernel,
            BorderMode::Reflect101,
            0.0,
        ));
    }
    let dog = gaussian
        .windows(2)
        .map(|pair| pair[1].iter().zip(&pair[0]).map(|(a, b)| a - b).collect())
        .collect();
    SiftOctaveCpu {
        size,
        gaussian,
        dog,
    }
}

fn at(plane: &[f32], size: [u32; 2], x: i64, y: i64) -> f32 {
    plane[(y * i64::from(size[0]) + x) as usize]
}

/// Refined extrema of one `DoG` layer, mirroring the shader.
fn extrema(planes: &SiftOctaveCpu, octave: u32, layer: u32, params: &SiftParams) -> Vec<Candidate> {
    let [w, h] = planes.size;
    let mut out = Vec::new();
    if w <= 2 * IMG_BORDER || h <= 2 * IMG_BORDER {
        return out;
    }
    let prefilter = 0.5 * params.contrast_threshold / params.layers as f32;
    let cur = &planes.dog[layer as usize];
    for y in IMG_BORDER..h - IMG_BORDER {
        for x in IMG_BORDER..w - IMG_BORDER {
            let val = at(cur, planes.size, i64::from(x), i64::from(y));
            if !(val.abs() > prefilter) {
                continue;
            }
            let positive = val > 0.0;
            let mut keeps = true;
            'neighbours: for rel in -1i64..=1 {
                let plane = &planes.dog[(i64::from(layer) + rel) as usize];
                for dy in -1i64..=1 {
                    for dx in -1i64..=1 {
                        if rel == 0 && dx == 0 && dy == 0 {
                            continue;
                        }
                        let n = at(plane, planes.size, i64::from(x) + dx, i64::from(y) + dy);
                        if !(if positive { val >= n } else { val <= n }) {
                            keeps = false;
                            break 'neighbours;
                        }
                    }
                }
            }
            if !keeps {
                continue;
            }
            if let Some(candidate) = refine(planes, octave, layer, x, y, params) {
                out.push(candidate);
            }
        }
    }
    out
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "coordinates and layer positions are small exact values"
)]
fn refine(
    planes: &SiftOctaveCpu,
    octave: u32,
    layer: u32,
    x: u32,
    y: u32,
    params: &SiftParams,
) -> Option<Candidate> {
    let size = planes.size;
    let dog = |l: i64, px: i64, py: i64| at(&planes.dog[l as usize], size, px, py);
    let (mut cx, mut cy, mut cl) = (i64::from(x), i64::from(y), i64::from(layer));
    let (mut xc, mut xr, mut xi) = (0.0f32, 0.0f32, 0.0f32);
    let mut converged = false;
    for _ in 0..5 {
        let v = dog(cl, cx, cy);
        let grad = [
            (dog(cl, cx + 1, cy) - dog(cl, cx - 1, cy)) * 0.5,
            (dog(cl, cx, cy + 1) - dog(cl, cx, cy - 1)) * 0.5,
            (dog(cl + 1, cx, cy) - dog(cl - 1, cx, cy)) * 0.5,
        ];
        let dxx = dog(cl, cx + 1, cy) + dog(cl, cx - 1, cy) - 2.0 * v;
        let dyy = dog(cl, cx, cy + 1) + dog(cl, cx, cy - 1) - 2.0 * v;
        let dss = dog(cl + 1, cx, cy) + dog(cl - 1, cx, cy) - 2.0 * v;
        let dxy = (dog(cl, cx + 1, cy + 1) - dog(cl, cx - 1, cy + 1) - dog(cl, cx + 1, cy - 1)
            + dog(cl, cx - 1, cy - 1))
            * 0.25;
        let dxs = (dog(cl + 1, cx + 1, cy) - dog(cl + 1, cx - 1, cy) - dog(cl - 1, cx + 1, cy)
            + dog(cl - 1, cx - 1, cy))
            * 0.25;
        let dys = (dog(cl + 1, cx, cy + 1) - dog(cl + 1, cx, cy - 1) - dog(cl - 1, cx, cy + 1)
            + dog(cl - 1, cx, cy - 1))
            * 0.25;
        let det = dxx * (dyy * dss - dys * dys) - dxy * (dxy * dss - dys * dxs)
            + dxs * (dxy * dys - dyy * dxs);
        if det == 0.0 || !det.is_finite() {
            return None;
        }
        let inv = 1.0 / det;
        xc = -inv
            * (grad[0] * (dyy * dss - dys * dys)
                + grad[1] * (dxs * dys - dxy * dss)
                + grad[2] * (dxy * dys - dxs * dyy));
        xr = -inv
            * (grad[0] * (dxs * dys - dxy * dss)
                + grad[1] * (dxx * dss - dxs * dxs)
                + grad[2] * (dxy * dxs - dxx * dys));
        xi = -inv
            * (grad[0] * (dxy * dys - dxs * dyy)
                + grad[1] * (dxy * dxs - dxx * dys)
                + grad[2] * (dxx * dyy - dxy * dxy));
        if xc.abs() < 0.5 && xr.abs() < 0.5 && xi.abs() < 0.5 {
            converged = true;
            break;
        }
        if !xc.is_finite() || !xr.is_finite() || !xi.is_finite() {
            return None;
        }
        cx += i64::from(xc.round_ties_even() as i32);
        cy += i64::from(xr.round_ties_even() as i32);
        cl += i64::from(xi.round_ties_even() as i32);
        if cl < 1
            || cl > i64::from(params.layers)
            || cx < i64::from(IMG_BORDER)
            || cx >= i64::from(size[0] - IMG_BORDER)
            || cy < i64::from(IMG_BORDER)
            || cy >= i64::from(size[1] - IMG_BORDER)
        {
            return None;
        }
    }
    if !converged {
        return None;
    }
    let v = dog(cl, cx, cy);
    let dx = (dog(cl, cx + 1, cy) - dog(cl, cx - 1, cy)) * 0.5;
    let dy = (dog(cl, cx, cy + 1) - dog(cl, cx, cy - 1)) * 0.5;
    let ds = (dog(cl + 1, cx, cy) - dog(cl - 1, cx, cy)) * 0.5;
    let contr = v + 0.5 * (dx * xc + dy * xr + ds * xi);
    if contr.abs() * (params.layers as f32) < params.contrast_threshold {
        return None;
    }
    let dxx = dog(cl, cx + 1, cy) + dog(cl, cx - 1, cy) - 2.0 * v;
    let dyy = dog(cl, cx, cy + 1) + dog(cl, cx, cy - 1) - 2.0 * v;
    let dxy = (dog(cl, cx + 1, cy + 1) - dog(cl, cx - 1, cy + 1) - dog(cl, cx + 1, cy - 1)
        + dog(cl, cx - 1, cy - 1))
        * 0.25;
    let tr = dxx + dyy;
    let det = dxx * dyy - dxy * dxy;
    let edge = params.edge_threshold;
    if det <= 0.0 || tr * tr * edge >= (edge + 1.0) * (edge + 1.0) * det {
        return None;
    }
    Some(Candidate {
        x: cx as f32 + xc,
        y: cy as f32 + xr,
        layer_pos: cl as f32 + xi,
        response: contr.abs(),
        octave,
    })
}

/// SIFT keypoints and descriptors of a row-major gray
/// image, strongest response first.
///
/// Mirrors `Ephekta::cv_sift_detect_and_compute` without
/// its candidate-capacity error: the reference returns
/// every extremum up to `max_keypoints`.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "octave indices and scales are small exact values"
)]
pub fn sift_detect_and_compute(
    src: &[f32],
    size: [u32; 2],
    params: &SiftParams,
) -> (Vec<SiftKeypoint>, Vec<[f32; SIFT_DESCRIPTOR_LEN]>) {
    let pyramid = sift_pyramid(src, size, params);
    let mut candidates = Vec::new();
    for (octave, planes) in pyramid.iter().enumerate() {
        for layer in 1..=params.layers {
            candidates.extend(extrema(planes, octave as u32, layer, params));
        }
    }
    candidates.sort_by(|a, b| {
        b.response
            .total_cmp(&a.response)
            .then(a.octave.cmp(&b.octave))
            .then(a.y.total_cmp(&b.y))
            .then(a.x.total_cmp(&b.x))
    });
    if params.max_keypoints > 0 {
        candidates.truncate(params.max_keypoints as usize);
    }
    let mut paired = Vec::new();
    for candidate in &candidates {
        let planes = &pyramid[candidate.octave as usize];
        let layer = candidate.layer();
        let plane = &planes.gaussian[layer as usize];
        let scale = (1u32 << candidate.octave) as f32;
        for angle in orientations(plane, planes.size, candidate, params) {
            paired.push((
                SiftKeypoint {
                    x: candidate.x * scale,
                    y: candidate.y * scale,
                    size: 2.0 * params.layer_sigma(candidate.layer_pos) * scale,
                    angle,
                    response: candidate.response,
                    octave: candidate.octave,
                    layer,
                },
                descriptor(plane, planes.size, candidate, angle, params),
            ));
        }
    }
    paired.sort_by(|a, b| {
        b.0.response
            .total_cmp(&a.0.response)
            .then(a.0.octave.cmp(&b.0.octave))
            .then(a.0.y.total_cmp(&b.0.y))
            .then(a.0.x.total_cmp(&b.0.x))
            .then(a.0.angle.total_cmp(&b.0.angle))
    });
    if params.max_keypoints > 0 {
        paired.truncate(params.max_keypoints as usize);
    }
    paired.into_iter().unzip()
}

/// Brute-force descriptor matching, mirroring
/// `Ephekta::cv_sift_match`.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "descriptor indices fit u32 at practical sizes"
)]
pub fn sift_match(
    query: &[[f32; SIFT_DESCRIPTOR_LEN]],
    train: &[[f32; SIFT_DESCRIPTOR_LEN]],
    ratio: f32,
    cross_check: bool,
) -> Vec<SiftMatch> {
    let scan = |from: &[[f32; SIFT_DESCRIPTOR_LEN]], to: &[[f32; SIFT_DESCRIPTOR_LEN]]| {
        from.iter()
            .map(|q| {
                let (mut best, mut second, mut best_index) = (f32::MAX, f32::MAX, -1i64);
                for (t, candidate) in to.iter().enumerate() {
                    let dist: f32 = q
                        .iter()
                        .zip(candidate)
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum();
                    if dist < best {
                        second = best;
                        best = dist;
                        best_index = t as i64;
                    } else if dist < second {
                        second = dist;
                    }
                }
                (best_index, best, second)
            })
            .collect::<Vec<_>>()
    };
    if query.is_empty() || train.is_empty() || !ratio.is_finite() || ratio < 0.0 {
        return Vec::new();
    }
    let forward = scan(query, train);
    let reverse = if cross_check {
        Some(scan(train, query))
    } else {
        None
    };
    let ratio2 = ratio * ratio;
    let mut matches = Vec::new();
    for (index, &(best_index, best, second)) in forward.iter().enumerate() {
        if best_index < 0 {
            continue;
        }
        #[expect(
            clippy::neg_cmp_op_on_partial_ord,
            reason = "negated form rejects NaN distances, as kornia's matcher"
        )]
        if ratio2 < 1.0 && second < f32::MAX && !(best < ratio2 * second) {
            continue;
        }
        if let Some(reverse) = &reverse
            && reverse[best_index as usize].0 != index as i64
        {
            continue;
        }
        matches.push(SiftMatch {
            query: index as u32,
            train: best_index as u32,
            distance: best.sqrt(),
        });
    }
    matches
}
