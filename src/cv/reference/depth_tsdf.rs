//! CPU reference for the depth and TSDF kernels (slice 5).
//!
//! Mirrors `cv_depth.slang` and `cv_tsdf.slang` exactly: same
//! validity rule, median rank, projective signed distance,
//! truncation, running-mean update, ray march, crossing
//! interpolation, and trilinear-gradient normal, with the
//! same `fma` nesting so GPU results compare tightly.
//!
//! Algorithms adapted from kornia-rs
//! (<https://github.com/kornia/kornia-rs>), licensed under
//! the Apache License, Version 2.0; see `NOTICE` in the
//! repository root.

use super::super::{DepthIntrinsics, RaycastParams};

fn valid_depth(d: f32) -> bool {
    d > 0.0 && d.is_finite()
}

/// Flying-pixel mask of a row-major depth image (metres):
/// `1.0` flagged, `0.0` kept. Mirrors
/// [`crate::Ephekta::cv_depth_flying_pixel_mask`]; `src` must
/// hold `size[0] * size[1]` values.
#[must_use]
pub fn depth_flying_pixel_mask(
    src: &[f32],
    size: [u32; 2],
    abs_threshold: f32,
    rel_threshold: f32,
    min_valid: u32,
) -> Vec<f32> {
    let at = |x: i64, y: i64| {
        let cx = x.clamp(0, i64::from(size[0]) - 1);
        let cy = y.clamp(0, i64::from(size[1]) - 1);
        let index = usize::try_from(cy * i64::from(size[0]) + cx).unwrap_or(usize::MAX);
        src.get(index).copied().unwrap_or(0.0)
    };
    let mut dst = vec![0.0f32; (size[0] * size[1]) as usize];
    for y in 0..size[1] {
        for x in 0..size[0] {
            let d = at(i64::from(x), i64::from(y));
            if !valid_depth(d) {
                continue;
            }
            let mut values = [0.0f32; 9];
            let mut n = 0usize;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let v = at(i64::from(x) + dx, i64::from(y) + dy);
                    if valid_depth(v) {
                        let mut j = n;
                        while j > 0 && values.get(j - 1).copied().unwrap_or(0.0) > v {
                            let shifted = values.get(j - 1).copied().unwrap_or(0.0);
                            if let Some(slot) = values.get_mut(j) {
                                *slot = shifted;
                            }
                            j -= 1;
                        }
                        if let Some(slot) = values.get_mut(j) {
                            *slot = v;
                        }
                        n += 1;
                    }
                }
            }
            let median = values.get(n / 2).copied().unwrap_or(0.0);
            let limit = abs_threshold.max(rel_threshold * d);
            #[expect(clippy::cast_possible_truncation, reason = "n is at most 9")]
            let flagged = (n as u32) < min_valid || (d - median).abs() > limit;
            if flagged && let Some(slot) = dst.get_mut((y * size[0] + x) as usize) {
                *slot = 1.0;
            }
        }
    }
    dst
}

/// Depth with masked pixels replaced by NaN. Mirrors
/// [`crate::Ephekta::cv_depth_invalidate`].
#[must_use]
pub fn depth_invalidate(src: &[f32], mask: &[f32]) -> Vec<f32> {
    src.iter()
        .zip(mask)
        .map(|(d, m)| if *m == 0.0 { *d } else { f32::NAN })
        .collect()
}

const fn pose_point(pose: &[f32; 12], p: [f32; 3]) -> [f32; 3] {
    [
        pose[0].mul_add(p[0], pose[1].mul_add(p[1], pose[2].mul_add(p[2], pose[3]))),
        pose[4].mul_add(p[0], pose[5].mul_add(p[1], pose[6].mul_add(p[2], pose[7]))),
        pose[8].mul_add(
            p[0],
            pose[9].mul_add(p[1], pose[10].mul_add(p[2], pose[11])),
        ),
    ]
}

const fn pose_dir(pose: &[f32; 12], p: [f32; 3]) -> [f32; 3] {
    [
        pose[0].mul_add(p[0], pose[1].mul_add(p[1], pose[2] * p[2])),
        pose[4].mul_add(p[0], pose[5].mul_add(p[1], pose[6] * p[2])),
        pose[8].mul_add(p[0], pose[9].mul_add(p[1], pose[10] * p[2])),
    ]
}

/// Geometry of a reference TSDF volume, mirroring
/// [`crate::cv::TsdfVolume`]'s creation parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct TsdfGrid {
    pub dims: [u32; 3],
    pub voxel_size: f32,
    pub origin: [f32; 3],
    pub truncation: f32,
}

impl TsdfGrid {
    #[must_use]
    pub const fn new(dims: [u32; 3], voxel_size: f32, origin: [f32; 3], truncation: f32) -> Self {
        Self {
            dims,
            voxel_size,
            origin,
            truncation,
        }
    }

    #[must_use]
    pub const fn voxel_count(&self) -> usize {
        (self.dims[0] * self.dims[1] * self.dims[2]) as usize
    }
}

/// Fold one depth image into reference voxels.
///
/// Voxels are `[tsdf, weight]`, x fastest. Mirrors
/// [`crate::Ephekta::cv_tsdf_integrate`]; `voxels` must hold
/// `grid.voxel_count()` entries and `depth`
/// `depth_size[0] * depth_size[1]` values.
#[expect(
    clippy::too_many_arguments,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "mirrors the GPU entry point; indices are exact at these caps"
)]
pub fn tsdf_integrate(
    voxels: &mut [[f32; 2]],
    grid: &TsdfGrid,
    depth: &[f32],
    depth_size: [u32; 2],
    intrinsics: DepthIntrinsics,
    sensor_from_volume: [f32; 12],
    depth_range: [f32; 2],
    max_weight: u32,
) {
    let inv_trunc = 1.0 / grid.truncation;
    for z in 0..grid.dims[2] {
        for y in 0..grid.dims[1] {
            for x in 0..grid.dims[0] {
                let centre = [
                    (x as f32 + 0.5).mul_add(grid.voxel_size, grid.origin[0]),
                    (y as f32 + 0.5).mul_add(grid.voxel_size, grid.origin[1]),
                    (z as f32 + 0.5).mul_add(grid.voxel_size, grid.origin[2]),
                ];
                let sensor = pose_point(&sensor_from_volume, centre);
                if sensor[2].is_nan() || sensor[2] < depth_range[0] {
                    continue;
                }
                let iz = 1.0 / sensor[2];
                let proj_u = intrinsics.fx.mul_add(sensor[0] * iz, intrinsics.cx);
                let proj_v = intrinsics.fy.mul_add(sensor[1] * iz, intrinsics.cy);
                let (uh, vh) = (proj_u + 0.5, proj_v + 0.5);
                if !(uh >= 0.0
                    && uh < depth_size[0] as f32
                    && vh >= 0.0
                    && vh < depth_size[1] as f32)
                {
                    continue;
                }
                let index = vh as usize * depth_size[0] as usize + uh as usize;
                let measured = depth.get(index).copied().unwrap_or(0.0);
                if !(valid_depth(measured)
                    && measured >= depth_range[0]
                    && measured < depth_range[1])
                {
                    continue;
                }
                let sdf = measured - sensor[2];
                if sdf.is_nan() || sdf < -grid.truncation {
                    continue;
                }
                let tsd = if sdf < grid.truncation {
                    sdf * inv_trunc
                } else {
                    1.0
                }
                .clamp(-1.0, 1.0);
                let voxel_index = (x + grid.dims[0] * (y + grid.dims[1] * z)) as usize;
                if let Some(voxel) = voxels.get_mut(voxel_index) {
                    let n = voxel[1] + 1.0;
                    voxel[0] = (tsd - voxel[0]).mul_add(1.0 / n, voxel[0]);
                    voxel[1] = n.min(max_weight as f32);
                }
            }
        }
    }
}

fn sample_voxel(
    voxels: &[[f32; 2]],
    grid: &TsdfGrid,
    g: [i64; 3],
    weight_threshold: u32,
) -> Option<f32> {
    if g.iter()
        .zip(grid.dims)
        .any(|(coord, dim)| *coord < 0 || *coord >= i64::from(dim))
    {
        return None;
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "g is inside the grid here"
    )]
    let index = (g[0] + i64::from(grid.dims[0]) * (g[1] + i64::from(grid.dims[1]) * g[2])) as usize;
    let voxel = voxels.get(index)?;
    #[expect(
        clippy::cast_precision_loss,
        reason = "weight threshold is exact in f32 at practical caps"
    )]
    (voxel[1] >= weight_threshold as f32).then_some(voxel[0])
}

fn lerp_fma(a: f32, b: f32, t: f32) -> f32 {
    t.mul_add(b - a, a)
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "grid coordinates are small integers"
)]
fn raycast_normal(
    voxels: &[[f32; 2]],
    grid: &TsdfGrid,
    volume_from_sensor: &[f32; 12],
    weight_threshold: u32,
    p: [f32; 3],
    vertex: [f32; 3],
) -> [f32; 3] {
    let q = [
        (p[0] - grid.origin[0]) / grid.voxel_size - 0.5,
        (p[1] - grid.origin[1]) / grid.voxel_size - 0.5,
        (p[2] - grid.origin[2]) / grid.voxel_size - 0.5,
    ];
    let g0 = [
        q[0].floor() as i64,
        q[1].floor() as i64,
        q[2].floor() as i64,
    ];
    let al = [
        q[0] - g0[0] as f32,
        q[1] - g0[1] as f32,
        q[2] - g0[2] as f32,
    ];
    let mut f = [0.0f32; 8];
    for (i, slot) in f.iter_mut().enumerate() {
        let g = [
            g0[0] + i64::try_from(i & 1).unwrap_or(0),
            g0[1] + i64::try_from((i >> 1) & 1).unwrap_or(0),
            g0[2] + i64::try_from((i >> 2) & 1).unwrap_or(0),
        ];
        let Some(value) = sample_voxel(voxels, grid, g, weight_threshold) else {
            return [0.0; 3];
        };
        *slot = value;
    }
    let gradient = [
        lerp_fma(
            lerp_fma(f[1] - f[0], f[3] - f[2], al[1]),
            lerp_fma(f[5] - f[4], f[7] - f[6], al[1]),
            al[2],
        ),
        lerp_fma(
            lerp_fma(f[2] - f[0], f[3] - f[1], al[0]),
            lerp_fma(f[6] - f[4], f[7] - f[5], al[0]),
            al[2],
        ),
        lerp_fma(
            lerp_fma(f[4] - f[0], f[5] - f[1], al[0]),
            lerp_fma(f[6] - f[2], f[7] - f[3], al[0]),
            al[1],
        ),
    ];
    // Camera-from-volume rotation is the transpose.
    let p = volume_from_sensor;
    let gc = [
        p[0].mul_add(gradient[0], p[4].mul_add(gradient[1], p[8] * gradient[2])),
        p[1].mul_add(gradient[0], p[5].mul_add(gradient[1], p[9] * gradient[2])),
        p[2].mul_add(gradient[0], p[6].mul_add(gradient[1], p[10] * gradient[2])),
    ];
    let l2 = gc[0].mul_add(gc[0], gc[1].mul_add(gc[1], gc[2] * gc[2]));
    if l2.is_nan() || l2 <= 0.0 {
        return [0.0; 3];
    }
    let inv = 1.0 / l2.sqrt();
    let mut n = [gc[0] * inv, gc[1] * inv, gc[2] * inv];
    if n[0].mul_add(vertex[0], n[1].mul_add(vertex[1], n[2] * vertex[2])) > 0.0 {
        n = [-n[0], -n[1], -n[2]];
    }
    n
}

/// Raycast reference voxels into depth and normal maps
/// (`[nx, ny, nz, hit]`). Mirrors
/// [`crate::Ephekta::cv_tsdf_raycast`], including the derived
/// step cap when `params.max_steps == 0`.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "mirrors the GPU entry point; coordinates are exact at these caps"
)]
pub fn tsdf_raycast(
    voxels: &[[f32; 2]],
    grid: &TsdfGrid,
    size: [u32; 2],
    intrinsics: DepthIntrinsics,
    volume_from_sensor: [f32; 12],
    params: &RaycastParams,
) -> (Vec<f32>, Vec<[f32; 4]>) {
    let max_steps = if params.max_steps == 0 {
        let steps = (2.0 * f64::from(params.depth_max - params.depth_min)
            / f64::from(grid.voxel_size))
        .ceil()
            + 2.0;
        if steps < f64::from(u32::MAX) {
            steps as u32
        } else {
            u32::MAX
        }
    } else {
        params.max_steps
    };
    let inv_focal = [1.0 / intrinsics.fx, 1.0 / intrinsics.fy];
    let ray_origin = [
        volume_from_sensor[3],
        volume_from_sensor[7],
        volume_from_sensor[11],
    ];
    let mut depth = vec![0.0f32; (size[0] * size[1]) as usize];
    let mut normals = vec![[0.0f32; 4]; (size[0] * size[1]) as usize];
    for y in 0..size[1] {
        for x in 0..size[0] {
            let xn = (x as f32 - intrinsics.cx) * inv_focal[0];
            let yn = (y as f32 - intrinsics.cy) * inv_focal[1];
            let dir = pose_dir(&volume_from_sensor, [xn, yn, 1.0]);
            let mut depth_z = params.depth_min;
            let mut prev: Option<(f32, f32)> = None;
            let mut hit_z = None;
            for _ in 0..max_steps {
                if depth_z.is_nan() || depth_z >= params.depth_max {
                    break;
                }
                let point = [
                    dir[0].mul_add(depth_z, ray_origin[0]),
                    dir[1].mul_add(depth_z, ray_origin[1]),
                    dir[2].mul_add(depth_z, ray_origin[2]),
                ];
                let voxel = [
                    ((point[0] - grid.origin[0]) / grid.voxel_size).floor() as i64,
                    ((point[1] - grid.origin[1]) / grid.voxel_size).floor() as i64,
                    ((point[2] - grid.origin[2]) / grid.voxel_size).floor() as i64,
                ];
                let Some(value) = sample_voxel(voxels, grid, voxel, params.weight_threshold) else {
                    prev = None;
                    depth_z += grid.voxel_size;
                    continue;
                };
                if let Some((prev_f, prev_z)) = prev
                    && prev_f >= 0.0
                    && value < 0.0
                {
                    let alpha = prev_f / (prev_f - value);
                    hit_z = Some(alpha.mul_add(depth_z - prev_z, prev_z));
                    break;
                }
                prev = Some((value, depth_z));
                let advance = value * grid.truncation;
                depth_z += if advance > grid.voxel_size {
                    advance
                } else {
                    grid.voxel_size
                };
            }
            if let Some(hit_z) = hit_z {
                let vertex = [xn * hit_z, yn * hit_z, hit_z];
                let point = [
                    dir[0].mul_add(hit_z, ray_origin[0]),
                    dir[1].mul_add(hit_z, ray_origin[1]),
                    dir[2].mul_add(hit_z, ray_origin[2]),
                ];
                let normal = raycast_normal(
                    voxels,
                    grid,
                    &volume_from_sensor,
                    params.weight_threshold,
                    point,
                    vertex,
                );
                let index = (y * size[0] + x) as usize;
                if let Some(slot) = depth.get_mut(index) {
                    *slot = hit_z;
                }
                if let Some(slot) = normals.get_mut(index) {
                    *slot = [normal[0], normal[1], normal[2], 1.0];
                }
            }
        }
    }
    (depth, normals)
}
