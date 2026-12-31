//! CV slice-5 tests: GPU depth processing and TSDF
//! integration/raycasting against the CPU reference in
//! `ephekta::cv::reference`. Skipped without an adapter and
//! on the Apple Paravirtual device (see `tests/common`); CI
//! sets `EPHEKTA_REQUIRE_GPU=1`.

use std::time::Duration;

use ephekta::Ephekta;
use ephekta::cv::reference::{self, TsdfGrid};
use ephekta::cv::{DepthIntrinsics, GrayImage, RaycastParams};
use ephekta::ngpu::api::{
    Device, Queue, TextureDataLayout, TextureDesc, TextureFlags, TextureFormat, TextureKind,
};

mod common;

use common::gpu;

fn upload_gray(
    fx: &Ephekta,
    device: &Device,
    queue: &Queue,
    size: [u32; 2],
    gray: &[f32],
) -> GrayImage {
    let texture = device
        .create_texture(&TextureDesc {
            label: Some("ephekta-cv-depth-test"),
            width: size[0],
            height: size[1],
            format: TextureFormat::Rgba32Float,
            kind: TextureKind::DirectInterpolated,
            flags: TextureFlags::COPY_SRC,
            mip_levels: 1,
        })
        .expect("texture");
    let mut raw = Vec::with_capacity(gray.len() * 16);
    for v in gray {
        for channel in [*v, *v, *v, 1.0] {
            raw.extend_from_slice(&channel.to_le_bytes());
        }
    }
    queue
        .write_texture(
            &texture,
            &raw,
            &TextureDataLayout {
                mip_level: 0,
                x: 0,
                y: 0,
                width: size[0],
                height: size[1],
            },
        )
        .expect("upload");
    fx.cv_gray(&texture).expect("gray")
}

fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() < tol || (a.is_nan() && e.is_nan()),
            "pixel {i}: {a} vs {e}"
        );
    }
}

/// A fronto-parallel plane at 1 m with a spike, a hole, and
/// a step to 1.4 m on the right third.
fn depth_scene(size: [u32; 2]) -> Vec<f32> {
    let mut depth = vec![1.0f32; (size[0] * size[1]) as usize];
    for y in 0..size[1] {
        for x in size[0] * 2 / 3..size[0] {
            depth[(y * size[0] + x) as usize] = 1.4;
        }
    }
    depth[(10 * size[0] + 10) as usize] = 1.5;
    depth[(20 * size[0] + 20) as usize] = f32::NAN;
    depth[(30 * size[0] + 5) as usize] = 0.0;
    depth
}

#[test]
fn reference_depth_known_values() {
    // A 1 m surface with one sample stranded at 1.5 m flags
    // only the spike; the hole is not a flying pixel.
    let size = [5, 5];
    let mut depth = vec![1.0f32; 25];
    depth[12] = 1.5;
    depth[0] = f32::NAN;
    let mask = reference::depth_flying_pixel_mask(&depth, size, 0.04, 0.025, 4);
    assert_eq!(mask[12], 1.0);
    assert_eq!(mask.iter().filter(|&&v| v != 0.0).count(), 1);
    let cleaned = reference::depth_invalidate(&depth, &mask);
    assert!(cleaned[12].is_nan());
    assert_eq!(cleaned[1], 1.0);
    // A clean step flags nothing.
    let mut step = vec![1.0f32; 36];
    for y in 0..6 {
        for x in 3..6 {
            step[y * 6 + x] = 1.4;
        }
    }
    let mask = reference::depth_flying_pixel_mask(&step, [6, 6], 0.04, 0.025, 4);
    assert!(mask.iter().all(|&v| v == 0.0));
}

#[test]
fn depth_mask_and_invalidate_match_reference() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    let size = [64, 48];
    let depth = depth_scene(size);
    let src = upload_gray(&fx, &device, &queue, size, &depth);
    for (abs, rel, min_valid) in [(0.04, 0.025, 4), (0.1, 0.0, 9), (0.0, 0.5, 1)] {
        let mask = fx
            .cv_depth_flying_pixel_mask(&src, abs, rel, min_valid)
            .expect("mask");
        let actual = mask.read_pixels(&fx).expect("read mask");
        let expected = reference::depth_flying_pixel_mask(&depth, size, abs, rel, min_valid);
        assert_close(&actual, &expected, 1e-6);
        let cleaned = fx.cv_depth_invalidate(&src, &mask).expect("invalidate");
        let actual = cleaned.read_pixels(&fx).expect("read cleaned");
        let expected = reference::depth_invalidate(&depth, &expected);
        assert_close(&actual, &expected, 1e-5);
    }
    // Invalid parameters are rejected, not silently applied.
    assert!(
        fx.cv_depth_flying_pixel_mask(&src, f32::NAN, 0.1, 4)
            .is_err()
    );
    assert!(fx.cv_depth_flying_pixel_mask(&src, 0.1, -0.1, 4).is_err());
    let small = upload_gray(&fx, &device, &queue, [4, 4], &[1.0; 16]);
    assert!(fx.cv_depth_invalidate(&src, &small).is_err());
    // The upload/gray work above is fire-and-forget; wait for
    // it before the device and queue drop. Dropping them with
    // submissions still in flight crashed DX12/WARP with an
    // access violation (see the TSDF invalid-parameter test).
    queue
        .wait_until_idle_timeout(Duration::from_secs(30))
        .expect("wait idle");
}

const IDENTITY: [f32; 12] = [
    1.0, 0.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, 0.0, //
    0.0, 0.0, 1.0, 0.0,
];

#[test]
fn reference_tsdf_known_values() {
    // One integration of a 1 m plane: voxels just in front of
    // the plane are positive, just behind negative, far
    // behind untouched (sdf below -truncation is skipped).
    let grid = TsdfGrid::new([16, 12, 16], 0.05, [-0.4, -0.3, 0.4], 0.15);
    let size = [64, 48];
    let depth = vec![1.0f32; (size[0] * size[1]) as usize];
    let intrinsics = DepthIntrinsics::new(50.0, 50.0, 31.5, 23.5);
    let mut voxels = vec![[0.0f32; 2]; grid.voxel_count()];
    reference::tsdf_integrate(
        &mut voxels,
        &grid,
        &depth,
        size,
        intrinsics,
        IDENTITY,
        [0.1, 5.0],
        10,
    );
    let at = |x: usize, y: usize, z: usize| voxels[x + 16 * (y + 12 * z)];
    // Centre voxel column: z centres 0.925 (index 10) and
    // 1.075 (index 13) straddle the plane at 1.0.
    assert!(at(8, 6, 10)[0] > 0.0 && (at(8, 6, 10)[1] - 1.0).abs() < 1e-6);
    assert!(at(8, 6, 13)[0] < 0.0 && (at(8, 6, 13)[1] - 1.0).abs() < 1e-6);
    assert_eq!(at(8, 6, 15), [0.0, 0.0]);
    // Raycast back: centre depth near 1 m, normal facing the
    // camera.
    let (depth_map, normals) = reference::tsdf_raycast(
        &voxels,
        &grid,
        size,
        intrinsics,
        IDENTITY,
        &RaycastParams::new(0.1, 2.0),
    );
    let centre = (24 * 64 + 32) as usize;
    assert!(
        (depth_map[centre] - 1.0).abs() < 0.05,
        "{}",
        depth_map[centre]
    );
    assert!(normals[centre][2] < -0.9, "{:?}", normals[centre]);
    assert_eq!(normals[centre][3], 1.0);
}

#[test]
fn tsdf_integrate_and_raycast_match_reference() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    let size = [64, 48];
    let depth = vec![1.0f32; (size[0] * size[1]) as usize];
    let src = upload_gray(&fx, &device, &queue, size, &depth);
    let intrinsics = DepthIntrinsics::new(50.0, 50.0, 31.5, 23.5);
    let grid = TsdfGrid::new([32, 24, 16], 0.05, [-0.8, -0.6, 0.4], 0.15);
    let volume = fx
        .cv_tsdf_volume(grid.dims, grid.voxel_size, grid.origin, grid.truncation)
        .expect("volume");
    // Two views: identity, then the sensor shifted +0.1 m in
    // x (sensor_from_volume translates by -0.1).
    let shifted = [
        1.0, 0.0, 0.0, -0.1, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0,
    ];
    let mut expected_voxels = vec![[0.0f32; 2]; grid.voxel_count()];
    for pose in [IDENTITY, shifted] {
        fx.cv_tsdf_integrate(&volume, &src, intrinsics, pose, [0.1, 5.0], 10)
            .expect("integrate");
        reference::tsdf_integrate(
            &mut expected_voxels,
            &grid,
            &depth,
            size,
            intrinsics,
            pose,
            [0.1, 5.0],
            10,
        );
    }
    let actual_voxels = volume.read_voxels(&fx).expect("read voxels");
    assert_eq!(actual_voxels.len(), expected_voxels.len());
    for (i, (a, e)) in actual_voxels.iter().zip(&expected_voxels).enumerate() {
        assert!(
            (a[0] - e[0]).abs() < 1e-5 && (a[1] - e[1]).abs() < 1e-6,
            "voxel {i}: {a:?} vs {e:?}"
        );
    }
    // Raycast from the shifted sensor position.
    let view = [
        1.0, 0.0, 0.0, 0.1, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0,
    ];
    let params = RaycastParams::new(0.1, 2.0);
    let maps = fx
        .cv_tsdf_raycast(&volume, size, intrinsics, view, &params)
        .expect("raycast");
    let (expected_depth, expected_normals) =
        reference::tsdf_raycast(&expected_voxels, &grid, size, intrinsics, view, &params);
    let actual_depth = maps.depth.read_pixels(&fx).expect("read depth");
    assert_close(&actual_depth, &expected_depth, 1e-5);
    let actual_normals = maps.read_normals(&fx).expect("read normals");
    assert_eq!(actual_normals.len(), expected_normals.len());
    for (i, (a, e)) in actual_normals.iter().zip(&expected_normals).enumerate() {
        for c in 0..4 {
            assert!(
                (a[c] - e[c]).abs() < 1e-5,
                "normal {i} ch {c}: {a:?} vs {e:?}"
            );
        }
    }
    let centre = (24 * 64 + 32) as usize;
    assert!((actual_depth[centre] - 1.0).abs() < 0.05);
    assert!(actual_normals[centre][2] < -0.9);
}

#[test]
fn tsdf_invalid_parameters_are_rejected() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    let size = [64, 48];
    let depth = vec![1.0f32; (size[0] * size[1]) as usize];
    let src = upload_gray(&fx, &device, &queue, size, &depth);
    let intrinsics = DepthIntrinsics::new(50.0, 50.0, 31.5, 23.5);
    let volume = fx
        .cv_tsdf_volume([4, 4, 4], 0.05, [0.0; 3], 0.15)
        .expect("volume");
    // Invalid parameters are rejected.
    assert!(fx.cv_tsdf_volume([0, 4, 4], 0.05, [0.0; 3], 0.15).is_err());
    assert!(
        fx.cv_tsdf_volume([512, 512, 512], 0.05, [0.0; 3], 0.15)
            .is_err()
    );
    assert!(fx.cv_tsdf_volume([4, 4, 4], -0.05, [0.0; 3], 0.15).is_err());
    assert!(
        fx.cv_tsdf_integrate(
            &volume,
            &src,
            DepthIntrinsics::new(0.0, 50.0, 0.0, 0.0),
            IDENTITY,
            [0.1, 5.0],
            10,
        )
        .is_err()
    );
    let mut bad_pose = IDENTITY;
    bad_pose[3] = f32::NAN;
    assert!(
        fx.cv_tsdf_integrate(&volume, &src, intrinsics, bad_pose, [0.1, 5.0], 10)
            .is_err()
    );
    assert!(
        fx.cv_tsdf_integrate(&volume, &src, intrinsics, IDENTITY, [0.1, 5.0], 0)
            .is_err()
    );
    assert!(
        fx.cv_tsdf_raycast(
            &volume,
            size,
            intrinsics,
            IDENTITY,
            &RaycastParams::new(2.0, 1.0),
        )
        .is_err()
    );
    // Every rejection above is CPU-side, so nothing since the
    // upload/gray/volume-clear submissions has synchronized.
    // Wait for that fire-and-forget work before the device
    // and queue drop: tearing them down with submissions in
    // flight crashed DX12/WARP with an access violation.
    queue
        .wait_until_idle_timeout(Duration::from_secs(30))
        .expect("wait idle");
}
