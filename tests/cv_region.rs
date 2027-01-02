//! CV slice-8 tests: GPU integral image / distance
//! transform / connected components against the CPU
//! reference in `ephekta::cv::reference`. Skipped without
//! an adapter and on the Apple Paravirtual device (see
//! `tests/common`); CI sets `EPHEKTA_REQUIRE_GPU=1`.

use ephekta::Ephekta;
use ephekta::cv::{Connectivity, GrayImage, reference};
use ephekta::ngpu::api::device::{Device, Queue};
use ephekta::ngpu::api::resource::{TextureDataLayout, TextureFlags, TextureFormat, TextureKind};

mod common;

use common::with_gpu;
#[path = "common/texture.rs"]
mod common_texture;
use common_texture::create_texture;

fn upload_gray<'d>(
    fx: &Ephekta<'d>,
    device: &Device<'d>,
    queue: &Queue<'d>,
    size: [u32; 2],
    gray: &[f32],
) -> GrayImage<'d> {
    let texture = create_texture(
        device,
        Some("ephekta-cv-region-test"),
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

/// Binary pattern with blobs, a diagonal touch (one
/// component under 8-connectivity, two under 4), a ring,
/// and isolated pixels.
fn binary_pattern(size: [u32; 2]) -> Vec<f32> {
    let [w, h] = size;
    (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let blob = (4..12).contains(&x) && (3..9).contains(&y);
            let diag_a = (16..20).contains(&x) && (3..7).contains(&y);
            let diag_b = (20..24).contains(&x) && (7..11).contains(&y);
            let ring = (28..36).contains(&x)
                && (12..20).contains(&y)
                && (x == 28 || x == 35 || y == 12 || y == 19);
            let speckle = (x * 31 + y * 17) % 53 == 0 && y > h / 2;
            f32::from(u8::from(blob || diag_a || diag_b || ring || speckle))
        })
        .collect()
}

#[test]
fn reference_region_known_values() {
    // Integral table and box sums (kornia's example).
    let table = reference::integral_image(&[1.0, 2.0, 3.0, 4.0], [2, 2]);
    assert_close(&table, &[1.0, 3.0, 4.0, 10.0], 1e-6);
    assert!((reference::integral_box_sum(&table, [2, 2], 1, 1, 1, 1) - 4.0).abs() < 1e-6);
    assert!((reference::integral_box_sum(&table, [2, 2], 0, 0, 1, 1) - 10.0).abs() < 1e-6);
    assert!((reference::integral_box_sum(&table, [2, 2], 0, 1, 1, 1) - 7.0).abs() < 1e-6);

    // Distance: single foreground pixel, empty, full.
    let mut single = vec![0.0f32; 25];
    single[12] = 1.0;
    let dist = reference::distance_transform(&single, [5, 5]);
    assert_close(&dist[12..13], &[0.0], 1e-6);
    assert_close(&dist[0..1], &[8.0f32.sqrt()], 1e-6);
    assert_close(&dist[11..12], &[1.0], 1e-6);
    let empty = reference::distance_transform(&[0.0; 9], [3, 3]);
    assert!(empty.iter().all(|v| (*v - 1e10).abs() < 1.0));
    let full = reference::distance_transform(&[1.0; 9], [3, 3]);
    assert!(full.iter().all(|v| *v == 0.0));

    // Components: diagonal touch splits under 4, joins
    // under 8; numbering is raster order.
    let diag = [1.0, 0.0, 0.0, 1.0];
    let four = reference::connected_components(&diag, [2, 2], Connectivity::Four);
    assert_eq!(four.count, 2);
    assert_eq!(four.labels, [1, 0, 0, 2]);
    let eight = reference::connected_components(&diag, [2, 2], Connectivity::Eight);
    assert_eq!(eight.count, 1);
    assert_eq!(eight.labels, [1, 0, 0, 1]);
    let none = reference::connected_components(&[0.0; 4], [2, 2], Connectivity::Eight);
    assert_eq!(none.count, 0);
    assert_eq!(none.labels, [0, 0, 0, 0]);
}

#[test]
fn integral_and_distance_match_reference() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        for size in [[64, 48], [67, 43], [1, 1], [1, 17], [17, 1]] {
            // Quarter levels: gray conversion of (v, v, v) is
            // v up to rounding, absorbed by the tolerance.
            let gray: Vec<f32> = (0..size[0] * size[1])
                .map(|i: u32| {
                    #[expect(clippy::cast_precision_loss, reason = "level 0..5 fits f32")]
                    let level = ((i.wrapping_mul(37).wrapping_add(i / 7 * 101)) % 5) as f32;
                    level * 0.25
                })
                .collect();
            let image = upload_gray(&fx, &device, &queue, size, &gray);
            let table = fx.cv_integral_image(&image).expect("integral");
            assert_close(
                &table.read_pixels(&fx).expect("readback"),
                &reference::integral_image(&gray, size),
                1e-3,
            );

            let binary = binary_pattern([size[0].max(40), size[1].max(24)]);
            let binary_size = [size[0].max(40), size[1].max(24)];
            let image = upload_gray(&fx, &device, &queue, binary_size, &binary);
            let dist = fx.cv_distance_transform(&image).expect("distance");
            assert_close(
                &dist.read_pixels(&fx).expect("readback"),
                &reference::distance_transform(&binary, binary_size),
                1e-3,
            );
        }

        // No foreground: 1e10 everywhere. All foreground: 0.
        for (value, expected) in [(0.0f32, 1e10f32), (1.0, 0.0)] {
            let gray = vec![value; 8 * 6];
            let image = upload_gray(&fx, &device, &queue, [8, 6], &gray);
            let dist = fx.cv_distance_transform(&image).expect("distance");
            let pixels = dist.read_pixels(&fx).expect("readback");
            assert!(
                pixels.iter().all(|v| (v - expected).abs() < 1.0),
                "value {value}: {pixels:?}"
            );
        }
    });
}

#[test]
fn connected_components_match_reference() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        for size in [[40, 24], [67, 43], [16, 16]] {
            let binary = binary_pattern(size);
            let image = upload_gray(&fx, &device, &queue, size, &binary);
            for connectivity in [Connectivity::Four, Connectivity::Eight] {
                let actual = fx
                    .cv_connected_components(&image, connectivity)
                    .expect("components");
                let expected = reference::connected_components(&binary, size, connectivity);
                assert_eq!(actual.count, expected.count, "{size:?} {connectivity:?}");
                assert_eq!(actual.labels, expected.labels, "{size:?} {connectivity:?}");
                assert_eq!(actual.size, size);
            }
        }

        // Empty and full images.
        for (value, count) in [(0.0f32, 0u32), (1.0, 1)] {
            let gray = vec![value; 8 * 6];
            let image = upload_gray(&fx, &device, &queue, [8, 6], &gray);
            let actual = fx
                .cv_connected_components(&image, Connectivity::Four)
                .expect("components");
            assert_eq!(actual.count, count);
        }
    });
}
