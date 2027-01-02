//! CV slice-4 tests: GPU warp / remap / filters / morphology
//! against the CPU reference in `ephekta::cv::reference`.
//! Skipped without an adapter and on the Apple Paravirtual
//! device (see `tests/common`); CI sets `EPHEKTA_REQUIRE_GPU=1`.

use ephekta::Ephekta;
use ephekta::cv::reference;
use ephekta::cv::{BorderMode, GrayImage, Interpolation, MorphShape};
use ephekta::ngpu::api::device::{Device, Queue};
use ephekta::ngpu::api::resource::{TextureDataLayout, TextureFlags, TextureFormat, TextureKind};

mod common;

use common::with_gpu;
#[path = "common/texture.rs"]
mod common_texture;
use common_texture::create_texture;

fn pattern_gray(size: [u32; 2]) -> Vec<f32> {
    (0..size[0] * size[1])
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test pattern indices")]
            let v = i as f32;
            v.mul_add(0.037, 0.13).fract()
        })
        .collect()
}

fn upload_gray<'d>(
    fx: &Ephekta<'d>,
    device: &Device<'d>,
    queue: &Queue<'d>,
    size: [u32; 2],
    gray: &[f32],
) -> GrayImage<'d> {
    let texture = create_texture(
        device,
        Some("ephekta-cv-transform-test"),
        [size[0], size[1]],
        TextureFormat::Rgba32Float,
        TextureKind::DirectInterpolated,
        TextureFlags::COPY_SRC,
        1,
    )
    .expect("texture");
    let mut raw = Vec::with_capacity(gray.len() * 16);
    for v in gray {
        for channel in [*v, *v, *v, 1.0] {
            raw.extend_from_slice(&channel.to_le_bytes());
        }
    }
    queue
        .write_texture_sync(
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
        assert!((a - e).abs() < tol, "pixel {i}: {a} vs {e}");
    }
}

#[test]
fn reference_transform_known_values() {
    // Identity warp and remap reproduce the input; a unit
    // translation shifts it with the border value entering.
    let size = [4, 3];
    #[expect(clippy::cast_precision_loss, reason = "small test values")]
    let src: Vec<f32> = (0..12).map(|i| i as f32).collect();
    let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    assert_close(
        &reference::warp_affine(
            &src,
            size,
            size,
            identity,
            Interpolation::Nearest,
            BorderMode::Constant,
            -1.0,
        ),
        &src,
        1e-6,
    );
    let shifted = reference::warp_affine(
        &src,
        size,
        size,
        [1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
        Interpolation::Nearest,
        BorderMode::Constant,
        -1.0,
    );
    assert_close(
        &shifted,
        &[
            -1.0, 0.0, 1.0, 2.0, -1.0, 4.0, 5.0, 6.0, -1.0, 8.0, 9.0, 10.0,
        ],
        1e-6,
    );
    // Singular matrix: all border value in the reference.
    assert_close(
        &reference::warp_perspective(
            &src,
            size,
            size,
            [0.0; 9],
            Interpolation::Bilinear,
            BorderMode::Constant,
            7.0,
        ),
        &[7.0; 12],
        1e-6,
    );

    // Flat image is invariant under every filter (replicate
    // border); median removes a single outlier; dilate spreads
    // a peak, erode removes it.
    let flat = vec![0.5f32; 9 * 9];
    assert_close(
        &reference::box_blur(&flat, [9, 9], 2, BorderMode::Replicate, 0.0),
        &flat,
        1e-6,
    );
    assert_close(
        &reference::gaussian_blur(&flat, [9, 9], 2, 1.0, BorderMode::Replicate, 0.0),
        &flat,
        1e-6,
    );
    assert_close(
        &reference::bilateral_filter(&flat, [9, 9], 2, 0.1, 2.0, BorderMode::Replicate, 0.0),
        &flat,
        1e-6,
    );
    let mut spike = vec![0.0f32; 5 * 5];
    spike[12] = 1.0;
    let median = reference::median_blur(&spike, [5, 5], 3, BorderMode::Replicate, 0.0);
    assert_eq!(median[12], 0.0);
    let dilated = reference::dilate(
        &spike,
        [5, 5],
        1,
        MorphShape::Box,
        BorderMode::Constant,
        0.0,
    );
    assert_eq!(dilated[6], 1.0);
    assert_eq!(dilated[0], 0.0);
    let eroded = reference::erode(
        &spike,
        [5, 5],
        1,
        MorphShape::Box,
        BorderMode::Constant,
        0.0,
    );
    assert!(eroded.iter().all(|v| *v == 0.0));
    // Cross element does not reach the diagonal.
    let cross = reference::dilate(
        &spike,
        [5, 5],
        1,
        MorphShape::Cross,
        BorderMode::Constant,
        0.0,
    );
    assert_eq!(cross[11], 1.0);
    assert_eq!(cross[6], 0.0);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one GPU comparison per transform and border"
)]
fn warp_and_remap_match_reference() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        let size = [37, 23];
        let gray = pattern_gray(size);
        let src = upload_gray(&fx, &device, &queue, size, &gray);
        let dst_size = [41, 29];

        // Rotation-ish affine and a perspective with a horizon
        // tilt, both interpolations and borders. The translations
        // are off-round on purpose: with ty = -2.0 some destination
        // pixels inverse-map exactly onto the source boundary
        // (y = 0) or a nearest-neighbour half-pixel, where the
        // constant-border gate and the rounding flip on a single
        // ulp of coordinate evaluation (observed: pixel 12, GPU
        // 0.5 vs reference border -0.25, from dot-product
        // contraction; the shader now uses explicit FMA matching
        // the reference). Keep every sample clear of the
        // discontinuities regardless.
        let affine = [0.9, -0.25, 3.0, 0.2, 1.1, -1.93];
        let perspective = [1.05, 0.08, -2.0, -0.04, 0.95, 1.5, 0.0012, -0.0008, 1.0];
        for interpolation in [Interpolation::Nearest, Interpolation::Bilinear] {
            for border in [
                BorderMode::Constant,
                BorderMode::Replicate,
                BorderMode::Reflect101,
            ] {
                let warped = fx
                    .cv_warp_affine(&src, dst_size, affine, interpolation, border, -0.25)
                    .expect("warp affine");
                assert_eq!(warped.size(), dst_size);
                assert_close(
                    &warped.read_pixels(&fx).expect("readback"),
                    &reference::warp_affine(
                        &gray,
                        size,
                        dst_size,
                        affine,
                        interpolation,
                        border,
                        -0.25,
                    ),
                    1e-5,
                );
                let warped = fx
                    .cv_warp_perspective(&src, dst_size, perspective, interpolation, border, -0.25)
                    .expect("warp perspective");
                assert_close(
                    &warped.read_pixels(&fx).expect("readback"),
                    &reference::warp_perspective(
                        &gray,
                        size,
                        dst_size,
                        perspective,
                        interpolation,
                        border,
                        -0.25,
                    ),
                    1e-5,
                );
            }
        }

        // Remap through a sinusoidal distortion field, including
        // out-of-image coordinates. The fractional offsets keep
        // samples off the exact boundary / half-pixel coordinates
        // (x = 0 and y = n + 0.5 in the first column) for the same
        // ulp reason as the affine above; the maps also pass
        // through the gray conversion on upload.
        let map_size = [31, 19];
        #[expect(clippy::cast_precision_loss, reason = "test coordinates")]
        let map_x: Vec<f32> = (0..map_size[0] * map_size[1])
            .map(|i| {
                ((i / map_size[0]) as f32 * 0.3)
                    .sin()
                    .mul_add(2.5, (i % map_size[0]) as f32 - 0.969)
            })
            .collect();
        #[expect(clippy::cast_precision_loss, reason = "test coordinates")]
        let map_y: Vec<f32> = (0..map_size[0] * map_size[1])
            .map(|i| {
                ((i % map_size[0]) as f32 * 0.2)
                    .cos()
                    .mul_add(1.5, (i / map_size[0]) as f32 + 0.017)
            })
            .collect();
        let u_map = upload_gray(&fx, &device, &queue, map_size, &map_x);
        let v_map = upload_gray(&fx, &device, &queue, map_size, &map_y);
        for interpolation in [Interpolation::Nearest, Interpolation::Bilinear] {
            let remapped = fx
                .cv_remap(
                    &src,
                    &u_map,
                    &v_map,
                    interpolation,
                    BorderMode::Constant,
                    -0.5,
                )
                .expect("remap");
            assert_eq!(remapped.size(), map_size);
            assert_close(
                &remapped.read_pixels(&fx).expect("readback"),
                &reference::remap(
                    &gray,
                    size,
                    &map_x,
                    &map_y,
                    map_size,
                    interpolation,
                    BorderMode::Constant,
                    -0.5,
                ),
                1e-5,
            );
        }

        // Invalid parameters are rejected, not panics.
        assert!(
            fx.cv_warp_affine(
                &src,
                dst_size,
                [0.0; 6],
                Interpolation::Bilinear,
                BorderMode::Constant,
                0.0
            )
            .is_err()
        );
        assert!(
            fx.cv_warp_perspective(
                &src,
                dst_size,
                [0.0; 9],
                Interpolation::Bilinear,
                BorderMode::Constant,
                0.0
            )
            .is_err()
        );
        assert!(
            fx.cv_remap(
                &src,
                &u_map,
                &src,
                Interpolation::Bilinear,
                BorderMode::Constant,
                0.0
            )
            .is_err()
        );
    });
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one GPU comparison per filter and border"
)]
fn filters_and_morphology_match_reference() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        let size = [37, 23];
        let gray = pattern_gray(size);
        let src = upload_gray(&fx, &device, &queue, size, &gray);

        for border in [
            BorderMode::Constant,
            BorderMode::Replicate,
            BorderMode::Reflect101,
        ] {
            let kernel_x = [-0.25, 0.5, 0.75, 0.5, -0.25];
            let kernel_y = [1.0, -2.0, 1.0];
            let filtered = fx
                .cv_separable_filter(&src, &kernel_x, &kernel_y, border, 0.125)
                .expect("separable");
            assert_close(
                &filtered.read_pixels(&fx).expect("readback"),
                &reference::separable_filter(&gray, size, &kernel_x, &kernel_y, border, 0.125),
                1e-5,
            );

            let boxed = fx.cv_box_blur(&src, 3, border, 0.125).expect("box");
            assert_close(
                &boxed.read_pixels(&fx).expect("readback"),
                &reference::box_blur(&gray, size, 3, border, 0.125),
                1e-5,
            );

            let gaussian = fx
                .cv_gaussian_blur(&src, 3, 1.4, border, 0.125)
                .expect("gaussian");
            assert_close(
                &gaussian.read_pixels(&fx).expect("readback"),
                &reference::gaussian_blur(&gray, size, 3, 1.4, border, 0.125),
                1e-5,
            );

            let bilateral = fx
                .cv_bilateral_filter(&src, 3, 0.15, 2.0, border, 0.125)
                .expect("bilateral");
            assert_close(
                &bilateral.read_pixels(&fx).expect("readback"),
                &reference::bilateral_filter(&gray, size, 3, 0.15, 2.0, border, 0.125),
                1e-5,
            );

            for kernel_size in [3, 5] {
                let median = fx
                    .cv_median_blur(&src, kernel_size, border, 0.125)
                    .expect("median");
                assert_close(
                    &median.read_pixels(&fx).expect("readback"),
                    &reference::median_blur(&gray, size, kernel_size, border, 0.125),
                    1e-6,
                );
            }

            for shape in [MorphShape::Box, MorphShape::Cross, MorphShape::Ellipse] {
                let dilated = fx.cv_dilate(&src, 2, shape, border, 0.125).expect("dilate");
                assert_close(
                    &dilated.read_pixels(&fx).expect("readback"),
                    &reference::dilate(&gray, size, 2, shape, border, 0.125),
                    1e-6,
                );
                let eroded = fx.cv_erode(&src, 2, shape, border, 0.125).expect("erode");
                assert_close(
                    &eroded.read_pixels(&fx).expect("readback"),
                    &reference::erode(&gray, size, 2, shape, border, 0.125),
                    1e-6,
                );
                let opened = fx
                    .cv_morph_open(&src, 2, shape, border, 0.125)
                    .expect("open");
                assert_close(
                    &opened.read_pixels(&fx).expect("readback"),
                    &reference::morph_open(&gray, size, 2, shape, border, 0.125),
                    1e-6,
                );
                let closed = fx
                    .cv_morph_close(&src, 2, shape, border, 0.125)
                    .expect("close");
                assert_close(
                    &closed.read_pixels(&fx).expect("readback"),
                    &reference::morph_close(&gray, size, 2, shape, border, 0.125),
                    1e-6,
                );
            }
        }

        // Invalid parameters are rejected, not panics.
        assert!(
            fx.cv_separable_filter(&src, &[], &[1.0], BorderMode::Replicate, 0.0)
                .is_err()
        );
        assert!(
            fx.cv_box_blur(&src, 64, BorderMode::Replicate, 0.0)
                .is_err()
        );
        assert!(
            fx.cv_gaussian_blur(&src, 2, 0.0, BorderMode::Replicate, 0.0)
                .is_err()
        );
        assert!(
            fx.cv_bilateral_filter(&src, 0, 0.1, 1.0, BorderMode::Replicate, 0.0)
                .is_err()
        );
        assert!(
            fx.cv_median_blur(&src, 4, BorderMode::Replicate, 0.0)
                .is_err()
        );
        assert!(
            fx.cv_dilate(&src, 17, MorphShape::Box, BorderMode::Replicate, 0.0)
                .is_err()
        );
    });
}
