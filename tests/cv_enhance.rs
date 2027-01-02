//! CV slice-6 tests: GPU histogram / equalization / CLAHE /
//! Canny against the CPU reference in
//! `ephekta::cv::reference`. Skipped without an adapter and
//! on the Apple Paravirtual device (see `tests/common`); CI
//! sets `EPHEKTA_REQUIRE_GPU=1`.

use ephekta::Ephekta;
use ephekta::cv::GrayImage;
use ephekta::cv::reference;
use ephekta::ngpu::api::device::{Device, Queue};
use ephekta::ngpu::api::resource::{TextureDataLayout, TextureFlags, TextureFormat, TextureKind};

mod common;

use common::with_gpu;
#[path = "common/texture.rs"]
mod common_texture;
use common_texture::create_texture;

/// Gray values on exact 256 levels, pseudo-random order, so
/// quantization is unambiguous on both sides.
fn pattern_gray(size: [u32; 2]) -> Vec<f32> {
    (0..size[0] * size[1])
        .map(|i| {
            let level = (i.wrapping_mul(37).wrapping_add(i / 7 * 101)) % 256;
            #[expect(clippy::cast_precision_loss, reason = "level fits f32")]
            let v = level as f32 / 255.0;
            v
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
        Some("ephekta-cv-enhance-test"),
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
fn reference_enhance_known_values() {
    // Quantization: clamps, NaN, round-half-to-even.
    assert_eq!(reference::quantize_level(-0.5), 0);
    assert_eq!(reference::quantize_level(f32::NAN), 0);
    assert_eq!(reference::quantize_level(1.5), 255);
    assert_eq!(reference::quantize_level(0.5 / 255.0), 0);
    assert_eq!(reference::quantize_level(1.5 / 255.0), 2);
    assert_eq!(reference::quantize_level(2.5 / 255.0), 2);

    // Histogram binning (level * bins) / 256.
    let src: Vec<f32> = [0u32, 2, 4, 128, 130, 132, 254, 255, 255]
        .iter()
        .map(|level| {
            #[expect(clippy::cast_precision_loss, reason = "level fits f32")]
            let v = *level as f32 / 255.0;
            v
        })
        .collect();
    assert_eq!(reference::histogram(&src, 3), [3, 3, 3]);
    assert_eq!(reference::histogram(&src, 256).iter().sum::<u32>(), 9);

    // Equalization: constant image is identity; a two-level
    // image stretches to the extremes.
    let flat = vec![100.0f32 / 255.0; 64];
    assert_close(&reference::equalize_hist(&flat), &flat, 1e-6);
    let two: Vec<f32> = (0..64)
        .map(|i| if i < 32 { 50.0 / 255.0 } else { 60.0 / 255.0 })
        .collect();
    let equalized = reference::equalize_hist(&two);
    assert_close(&equalized[..32], &[0.0; 32], 1e-6);
    assert_close(&equalized[32..], &[1.0; 32], 1e-6);

    // CLAHE: constant image stays constant.
    let clahe_flat = reference::clahe(&flat, [8, 8], 40.0, [4, 4]);
    assert!(clahe_flat.iter().all(|v| (*v - clahe_flat[0]).abs() < 1e-6));

    // CLAHE blend at an exact .5 tie: pixel 260 of the
    // 67x43 pattern (grid 8x8, clip 40) blends LUT levels
    // 42 and 33 with weights 17/18 and 1/18, exactly 41.5,
    // which rounds half-to-even to 42. A float blend lands
    // 1 ulp below the tie under fma and on it under
    // mul+add, so this pins the exact integer blend.
    let pattern = pattern_gray([67, 43]);
    let blended = reference::clahe(&pattern, [67, 43], 40.0, [8, 8]);
    assert_close(&blended[260..261], &[42.0 / 255.0], 1e-6);

    // Canny: flat image has no edges; a vertical step has an
    // edge column at the step.
    let flat_edges = reference::canny(&flat, [8, 8], 50.0, 150.0, false);
    assert!(flat_edges.iter().all(|v| *v == 0.0));
    let size = [16, 16];
    let step: Vec<f32> = (0..size[0] * size[1])
        .map(|i| if i % size[0] < 8 { 0.1 } else { 0.9 })
        .collect();
    let edges = reference::canny(&step, size, 50.0, 150.0, false);
    let edge_columns: Vec<u32> = (0..size[0])
        .filter(|x| edges[(8 * size[0] + x) as usize] > 0.0)
        .collect();
    assert_eq!(edge_columns.len(), 1, "one edge column: {edge_columns:?}");
    assert!((7..=8).contains(&edge_columns[0]));
}

#[test]
fn histogram_equalize_clahe_match_reference() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        for size in [[64, 48], [67, 43], [33, 9]] {
            let gray = pattern_gray(size);
            let image = upload_gray(&fx, &device, &queue, size, &gray);

            for bins in [256, 64, 10, 1] {
                assert_eq!(
                    fx.cv_histogram(&image, bins).expect("histogram"),
                    reference::histogram(&gray, bins),
                    "{size:?} bins={bins}"
                );
            }

            let equalized = fx.cv_equalize_hist(&image).expect("equalize");
            assert_close(
                &equalized.read_pixels(&fx).expect("readback"),
                &reference::equalize_hist(&gray),
                1e-6,
            );

            for grid in [[8, 8], [4, 3], [1, 1]] {
                for clip in [40.0, 2.5, 0.0] {
                    let clahe = fx.cv_clahe(&image, clip, grid).expect("clahe");
                    assert_close(
                        &clahe.read_pixels(&fx).expect("readback"),
                        &reference::clahe(&gray, size, clip, grid),
                        1e-6,
                    );
                }
            }
        }

        // Invalid parameters are rejected, not silently clamped.
        let gray = pattern_gray([8, 8]);
        let image = upload_gray(&fx, &device, &queue, [8, 8], &gray);
        assert!(fx.cv_histogram(&image, 0).is_err());
        assert!(fx.cv_histogram(&image, 257).is_err());
        assert!(fx.cv_clahe(&image, 40.0, [0, 8]).is_err());
        assert!(fx.cv_clahe(&image, f64::NAN, [8, 8]).is_err());
        assert!(fx.cv_canny(&image, f32::NAN, 150.0, false).is_err());
    });
}

#[test]
fn canny_matches_reference() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        for size in [[64, 48], [67, 43], [16, 16]] {
            let gray = pattern_gray(size);
            let image = upload_gray(&fx, &device, &queue, size, &gray);
            for (low, high, l2) in [
                (50.0, 150.0, false),
                (20.0, 60.0, false),
                (50.0, 150.0, true),
                (150.0, 50.0, false), // reversed: swapped
            ] {
                let edges = fx.cv_canny(&image, low, high, l2).expect("canny");
                assert_close(
                    &edges.read_pixels(&fx).expect("readback"),
                    &reference::canny(&gray, size, low, high, l2),
                    1e-6,
                );
            }
        }

        // Structured step plus a weak segment that only survives
        // through hysteresis reachability from the strong part.
        let size = [48, 32];
        let gray: Vec<f32> = (0..size[0] * size[1])
            .map(|i| {
                let (x, y) = (i % size[0], i / size[0]);
                if x < 24 {
                    0.1
                } else if y < 16 {
                    0.9 // strong step
                } else {
                    0.35 // weak step, connected to the strong one
                }
            })
            .collect();
        let image = upload_gray(&fx, &device, &queue, size, &gray);
        let edges = fx.cv_canny(&image, 100.0, 400.0, false).expect("canny");
        assert_close(
            &edges.read_pixels(&fx).expect("readback"),
            &reference::canny(&gray, size, 100.0, 400.0, false),
            1e-6,
        );
    });
}
