//! CV foundation tests: GPU gray / resize / pyramid against the
//! CPU reference in `ephekta::cv::reference`. Skipped without an
//! adapter and on the Apple Paravirtual device (see
//! `tests/common`); CI sets `EPHEKTA_REQUIRE_GPU=1`.

use ephekta::Ephekta;
use ephekta::cv::reference;
use ephekta::ngpu::api::device::{Device, Queue};
use ephekta::ngpu::api::resource::{TextureDataLayout, TextureFlags, TextureFormat, TextureKind};

mod common;

use common::with_gpu;
#[path = "common/texture.rs"]
mod common_texture;
use common_texture::{Texture, create_texture};

fn pattern(size: [u32; 2]) -> Vec<[f32; 4]> {
    (0..size[0] * size[1])
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test pattern indices")]
            let v = i as f32;
            [
                (v * 0.037).fract(),
                v.mul_add(0.011, 0.3).fract(),
                v.mul_add(0.053, 0.6).fract(),
                1.0,
            ]
        })
        .collect()
}

fn upload<'d>(
    device: &Device<'d>,
    queue: &Queue<'d>,
    size: [u32; 2],
    pixels: &[[f32; 4]],
) -> Texture<'d> {
    let texture = create_texture(
        device,
        Some("ephekta-cv-test-pattern"),
        [size[0], size[1]],
        TextureFormat::Rgba32Float,
        TextureKind::DirectInterpolated,
        TextureFlags::COPY_SRC,
        1,
    )
    .expect("texture");
    let mut raw = Vec::with_capacity(pixels.len() * 16);
    for px in pixels {
        for v in px {
            raw.extend_from_slice(&v.to_le_bytes());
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
    texture
}

fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!((a - e).abs() < tol, "pixel {i}: {a} vs {e}");
    }
}

#[test]
fn reference_known_values() {
    // BT.601: pure red/green/blue/white.
    let gray = reference::gray(&[
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
    ]);
    assert_close(&gray, &[0.299, 0.587, 0.114, 1.0], 1e-6);
    // Constant image is invariant under resize and pyr-down.
    let flat = vec![0.5f32; 8 * 6];
    assert_close(
        &reference::resize_bilinear(&flat, [8, 6], [5, 4]),
        &[0.5; 20],
        1e-6,
    );
    let (down, size) = reference::pyr_down(&flat, [8, 6]);
    assert_eq!(size, [4, 3]);
    assert_close(&down, &[0.5; 12], 1e-6);
}

#[test]
fn gray_resize_pyramid_match_reference() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        let size = [37, 23];
        let pixels = pattern(size);
        let texture = upload(&device, &queue, size, &pixels);

        let gray = fx.cv_gray(&texture).expect("gray");
        assert_eq!(gray.size(), size);
        let expected_gray = reference::gray(&pixels);
        assert_close(
            &gray.read_pixels(&fx).expect("readback"),
            &expected_gray,
            1e-5,
        );

        let resized = fx.cv_resize_gray(&gray, [19, 11]).expect("resize");
        assert_eq!(resized.size(), [19, 11]);
        assert_close(
            &resized.read_pixels(&fx).expect("readback"),
            &reference::resize_bilinear(&expected_gray, size, [19, 11]),
            1e-5,
        );

        let pyramid = fx.cv_gaussian_pyramid(&gray, 4).expect("pyramid");
        let sizes: Vec<[u32; 2]> = pyramid.iter().map(ephekta::cv::GrayImage::size).collect();
        assert_eq!(sizes, [[37, 23], [19, 12], [10, 6], [5, 3]]);
        let mut expected = expected_gray;
        let mut expected_size = size;
        for level in &pyramid[1..] {
            let (next, next_size) = reference::pyr_down(&expected, expected_size);
            expected = next;
            expected_size = next_size;
            assert_close(&level.read_pixels(&fx).expect("readback"), &expected, 1e-5);
        }
    });
}

fn squares(size: [u32; 2]) -> Vec<[f32; 4]> {
    // Dark background, two bright squares: eight corners.
    (0..size[0] * size[1])
        .map(|i| {
            let (x, y) = (i % size[0], i / size[0]);
            let inside = ((10..26).contains(&x) && (8..24).contains(&y))
                || ((40..52).contains(&x) && (30..42).contains(&y));
            let v = if inside { 0.9 } else { 0.1 };
            [v, v, v, 1.0]
        })
        .collect()
}

#[test]
fn reference_detection_known_values() {
    // Flat image: no FAST or Harris response anywhere.
    let flat = vec![0.5f32; 16 * 16];
    assert!(
        reference::fast_response(&flat, [16, 16], 0.1, 9)
            .iter()
            .all(|v| *v == 0.0)
    );
    assert!(
        reference::harris_response(&flat, [16, 16], 0.04)
            .iter()
            .all(|v| *v == 0.0)
    );

    // One bright square: FAST and Harris respond at its corners,
    // Harris not along a straight edge midpoint.
    let size = [32, 32];
    let gray: Vec<f32> = (0..size[0] * size[1])
        .map(|i| {
            let (x, y) = (i % size[0], i / size[0]);
            if (10..22).contains(&x) && (10..22).contains(&y) {
                0.9
            } else {
                0.1
            }
        })
        .collect();
    let fast = reference::fast_response(&gray, size, 0.2, 9);
    assert!(fast.iter().any(|v| *v > 0.0), "FAST corner response");
    // Border ring is always zero.
    assert!(fast[..32].iter().all(|v| *v == 0.0));
    let harris = reference::harris_response(&gray, size, 0.04);
    let at = |x: u32, y: u32| harris[(y * size[0] + x) as usize];
    assert!(at(10, 10) > 0.0, "Harris at corner");
    assert_eq!(at(16, 10), 0.0, "Harris on straight edge");

    // NMS + top-k: plateau resolves to one point (lowest raster
    // index), ordering is response desc then row then column.
    let mut response = vec![0.0f32; 10 * 10];
    response[2 * 10 + 2] = 5.0;
    response[2 * 10 + 3] = 5.0; // plateau neighbour, suppressed
    response[7 * 10 + 7] = 9.0;
    response[7 * 10 + 1] = 9.0;
    response[5 * 10 + 5] = 1.0; // below threshold
    let params = ephekta::cv::DetectParams::new(2.0, 10);
    let points = reference::detect(&response, [10, 10], &params);
    let coords: Vec<[u32; 2]> = points.iter().map(|p| [p.x, p.y]).collect();
    assert_eq!(coords, [[1, 7], [7, 7], [2, 2]]);
    let top2 = reference::detect(&response, [10, 10], &ephekta::cv::DetectParams::new(2.0, 2));
    assert_eq!(top2.len(), 2);
    assert_eq!([top2[0].x, top2[0].y], [1, 7]);
}

#[test]
fn fast_harris_and_detect_match_reference() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        let size = [64, 48];
        let pixels = squares(size);
        let texture = upload(&device, &queue, size, &pixels);
        let gray = fx.cv_gray(&texture).expect("gray");
        let expected_gray = reference::gray(&pixels);

        let fast = fx.cv_fast_response(&gray, 0.2, 9).expect("fast");
        let fast_pixels = fast.read_pixels(&fx).expect("readback");
        assert_close(
            &fast_pixels,
            &reference::fast_response(&expected_gray, size, 0.2, 9),
            1e-5,
        );

        let harris = fx.cv_harris_response(&gray, 0.04).expect("harris");
        let harris_pixels = harris.read_pixels(&fx).expect("readback");
        assert_close(
            &harris_pixels,
            &reference::harris_response(&expected_gray, size, 0.04),
            1e-6,
        );

        // GPU NMS + top-k against the reference run on the exact
        // response values the GPU produced.
        for (map, pixels, threshold) in
            [(&fast, &fast_pixels, 1.0), (&harris, &harris_pixels, 1e-4)]
        {
            let params = ephekta::cv::DetectParams::new(threshold, 100);
            let points = fx.cv_detect_points(map, &params).expect("detect");
            let expected = reference::detect(pixels, size, &params);
            assert!(!points.is_empty(), "corners detected");
            assert_eq!(points.len(), expected.len());
            for (a, e) in points.iter().zip(&expected) {
                assert_eq!([a.x, a.y], [e.x, e.y]);
                assert!((a.response - e.response).abs() < 1e-6);
            }
            // Top-k truncation keeps the strongest prefix.
            let top3 = fx
                .cv_detect_points(map, &ephekta::cv::DetectParams::new(threshold, 3))
                .expect("detect top3");
            assert_eq!(top3.len(), 3.min(points.len()));
            assert_eq!([top3[0].x, top3[0].y], [points[0].x, points[0].y]);
        }

        // Invalid parameters are rejected, not panics.
        assert!(fx.cv_fast_response(&gray, 0.0, 9).is_err());
        assert!(fx.cv_fast_response(&gray, 0.2, 17).is_err());
        assert!(fx.cv_harris_response(&gray, f32::NAN).is_err());
        assert!(
            fx.cv_detect_points(
                &fast,
                &ephekta::cv::DetectParams::new(1.0, 10).with_radius(0)
            )
            .is_err()
        );
    });
}

/// Smooth synthetic texture: sinusoids plus Gaussian bumps, so
/// Lucas-Kanade has well-conditioned structure everywhere.
fn texture_at(x: f32, y: f32) -> f32 {
    let bump = |cx: f32, cy: f32, sigma: f32| {
        let (dx, dy) = (x - cx, y - cy);
        (-f32::mul_add(dy, dy, dx * dx) / (2.0 * sigma * sigma)).exp()
    };
    0.4f32.mul_add(
        -bump(100.0, 38.0, 9.0),
        0.45f32.mul_add(
            bump(130.0, 90.0, 10.0),
            0.5f32.mul_add(
                bump(60.0, 50.0, 12.0),
                0.2f32.mul_add(
                    ((x + y) * 0.045).sin(),
                    (0.45 * x.mul_add(0.11, 1.7).sin()).mul_add(y.mul_add(0.13, -0.6).cos(), 0.45),
                ),
            ),
        ),
    )
}

/// Gray image of the texture translated by `shift`: the content
/// at `p` in the result sat at `p - shift` in the original, so
/// tracked points move by exactly `shift`.
fn translated(size: [u32; 2], shift: [f32; 2]) -> Vec<f32> {
    (0..size[0] * size[1])
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test coordinates")]
            let (x, y) = ((i % size[0]) as f32, (i / size[0]) as f32);
            texture_at(x - shift[0], y - shift[1])
        })
        .collect()
}

fn track_points_grid() -> Vec<[f32; 2]> {
    let mut points = Vec::new();
    for y in [40.0, 72.0, 104.0] {
        for x in [48.0, 80.0, 112.0, 144.0] {
            points.push([x, y]);
        }
    }
    points
}

fn assert_tracked(tracked: &[ephekta::cv::TrackedPoint], points: &[[f32; 2]], shift: [f32; 2]) {
    assert_eq!(tracked.len(), points.len());
    let mut worst = 0.0f32;
    for (track, point) in tracked.iter().zip(points) {
        assert!(track.status, "point {point:?} lost");
        let error = (track.position[0] - point[0] - shift[0])
            .hypot(track.position[1] - point[1] - shift[1]);
        worst = worst.max(error);
        assert!(
            error < 0.15,
            "shift {shift:?} point {point:?}: tracked to {:?}, shift error {error}",
            track.position
        );
        assert!(track.error < 0.02, "patch error {}", track.error);
    }
    assert!(worst < 0.15, "worst shift error {worst}");
}

#[test]
fn reference_tracking_known_translation() {
    let size = [192, 144];
    let prev = translated(size, [0.0, 0.0]);
    let points = track_points_grid();
    let params = ephekta::cv::TrackParams::new();
    // Subpixel shift, then a shift only the pyramid can capture.
    for shift in [[3.4, -2.3], [12.7, 8.2], [-9.6, 5.5]] {
        let next = translated(size, shift);
        let tracked = reference::track_points(&prev, &next, size, &points, &params);
        assert_tracked(&tracked, &points, shift);
    }

    // Flat image: no structure, every track is lost.
    let flat = vec![0.5f32; (size[0] * size[1]) as usize];
    let tracked = reference::track_points(&flat, &flat, size, &points, &params);
    assert!(tracked.iter().all(|track| !track.status));

    // A point outside the image is lost, not a panic.
    let tracked = reference::track_points(&prev, &prev, size, &[[-5.0, 40.0]], &params);
    assert!(!tracked[0].status);
}

#[test]
fn tracking_matches_known_translation() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        let size = [192, 144];
        let points = track_points_grid();
        let params = ephekta::cv::TrackParams::new();

        let to_rgba =
            |gray: &[f32]| -> Vec<[f32; 4]> { gray.iter().map(|v| [*v, *v, *v, 1.0]).collect() };
        let prev_gray = translated(size, [0.0, 0.0]);
        let prev = fx
            .cv_gray(&upload(&device, &queue, size, &to_rgba(&prev_gray)))
            .expect("gray prev");

        for shift in [[3.4, -2.3], [12.7, 8.2]] {
            let next_gray = translated(size, shift);
            let next = fx
                .cv_gray(&upload(&device, &queue, size, &to_rgba(&next_gray)))
                .expect("gray next");
            let tracked = fx
                .cv_track_points(&prev, &next, &points, &params)
                .expect("track");
            assert_tracked(&tracked, &points, shift);
            // And against the CPU reference on the same images.
            let expected = reference::track_points(&prev_gray, &next_gray, size, &points, &params);
            for (actual, reference) in tracked.iter().zip(&expected) {
                assert_eq!(actual.status, reference.status);
                let delta = (actual.position[0] - reference.position[0])
                    .hypot(actual.position[1] - reference.position[1]);
                assert!(delta < 0.05, "GPU vs reference delta {delta}");
            }
        }

        // Empty input and invalid parameters.
        assert_eq!(
            fx.cv_track_points(&prev, &prev, &[], &params)
                .expect("empty"),
            [] as [ephekta::cv::TrackedPoint; 0]
        );
        assert!(
            fx.cv_track_points(&prev, &prev, &points, &params.with_radius(0))
                .is_err()
        );
        assert!(
            fx.cv_track_points(&prev, &prev, &points, &params.with_radius(11))
                .is_err()
        );
        assert!(
            fx.cv_track_points(&prev, &prev, &points, &params.with_epsilon(f32::NAN))
                .is_err()
        );
    });
}
