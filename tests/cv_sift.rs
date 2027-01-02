//! CV slice-7 tests: GPU SIFT pyramid / detection /
//! description / matching against the CPU reference in
//! `ephekta::cv::reference`. Skipped without an adapter and
//! on the Apple Paravirtual device (see `tests/common`); CI
//! sets `EPHEKTA_REQUIRE_GPU=1`.

use ephekta::Ephekta;
use ephekta::cv::reference;
use ephekta::cv::{GrayImage, SiftParams};
use ephekta::ngpu::api::device::{Device, Queue};
use ephekta::ngpu::api::resource::{TextureDataLayout, TextureFlags, TextureFormat, TextureKind};

mod common;

use common::with_gpu;
#[path = "common/texture.rs"]
mod common_texture;
use common_texture::create_texture;

/// Gaussian blobs of several scales on a textured ground:
/// strong `DoG` extrema at the blob centres.
fn blob_gray(size: [u32; 2]) -> Vec<f32> {
    let blobs = [
        (30.0f32, 28.0f32, 3.0f32, 0.85f32),
        (78.0, 24.0, 5.0, -0.8),
        (52.0, 62.0, 2.2, 0.9),
        (96.0, 70.0, 7.0, 0.75),
        (22.0, 78.0, 4.0, -0.7),
        (104.0, 40.0, 2.6, 0.8),
    ];
    (0..size[0] * size[1])
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "image coordinates fit f32")]
            let (x, y) = ((i % size[0]) as f32, (i / size[0]) as f32);
            let mut v = (0.05 * (x * 0.35).sin()).mul_add((y * 0.29).cos(), 0.45);
            for (cx, cy, sigma, amp) in blobs {
                let d2 = (y - cy).mul_add(y - cy, (x - cx) * (x - cx));
                v = amp.mul_add((-d2 / (2.0 * sigma * sigma)).exp(), v);
            }
            v.clamp(0.0, 1.0)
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
        Some("ephekta-cv-sift-test"),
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
fn reference_sift_known_values() {
    let size = [128, 96];
    let gray = blob_gray(size);
    let params = SiftParams::new();

    // Pyramid shape: layers+3 Gaussian, layers+2 DoG.
    let pyramid = reference::sift_pyramid(&gray, size, &params);
    assert_ne!(pyramid.len(), 0);
    assert_eq!(pyramid[0].gaussian.len(), 6);
    assert_eq!(pyramid[0].dog.len(), 5);
    assert_eq!(pyramid[0].size, size);

    // Flat image: no extrema.
    let flat = vec![0.5f32; 64 * 64];
    let (keypoints, descriptors) = reference::sift_detect_and_compute(&flat, [64, 64], &params);
    assert!(keypoints.is_empty(), "flat image: {keypoints:?}");
    assert_eq!(descriptors.len(), 0);

    // Blobs are detected near their centres, with
    // descriptors in the 0..=255 scaled range.
    let (keypoints, descriptors) = reference::sift_detect_and_compute(&gray, size, &params);
    assert!(
        keypoints.len() >= 4,
        "expected blob keypoints, got {}: {keypoints:?}",
        keypoints.len()
    );
    assert_eq!(keypoints.len(), descriptors.len());
    for descriptor in &descriptors {
        assert!(descriptor.iter().all(|v| (0.0..=255.0).contains(v)));
        assert!(descriptor.iter().any(|v| *v > 0.0));
    }
    let near_blob = keypoints
        .iter()
        .filter(|kp| (kp.x - 30.0).abs() < 3.0 && (kp.y - 28.0).abs() < 3.0)
        .count();
    assert!(near_blob >= 1, "blob at (30, 28) detected: {keypoints:?}");

    // Self-matching is the identity under cross-check;
    // the ratio test keeps unambiguous matches.
    let matches = reference::sift_match(&descriptors, &descriptors, 1.0, true);
    assert_eq!(matches.len(), descriptors.len());
    for (i, m) in matches.iter().enumerate() {
        #[expect(clippy::cast_possible_truncation, reason = "small counts")]
        let i = i as u32;
        assert_eq!((m.query, m.train), (i, i));
        assert!(m.distance < 1e-3);
    }

    // Ratio test rejects ambiguous (duplicated) trains,
    // a lone train survives, empty sets match nothing.
    let one = [descriptors[0]];
    let duplicated = [descriptors[0], descriptors[0]];
    assert_eq!(
        reference::sift_match(&one, &duplicated, 0.8, false).len(),
        0
    );
    assert_eq!(reference::sift_match(&one, &one, 0.8, false).len(), 1);
    assert_eq!(reference::sift_match(&[], &one, 0.8, false).len(), 0);
    assert_eq!(reference::sift_match(&one, &[], 0.8, false).len(), 0);
}

#[test]
fn sift_pyramid_matches_reference() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        let size = [128, 96];
        let gray = blob_gray(size);
        let image = upload_gray(&fx, &device, &queue, size, &gray);
        let params = SiftParams::new().with_octaves(2);
        let pyramid = fx.cv_sift_pyramid(&image, &params).expect("pyramid");
        let expected = reference::sift_pyramid(&gray, size, &params);
        assert_eq!(pyramid.octaves.len(), expected.len());
        for (octave, expected_octave) in pyramid.octaves.iter().zip(&expected) {
            assert_eq!(octave.size, expected_octave.size);
            for (plane, expected_plane) in octave.gaussian.iter().zip(&expected_octave.gaussian) {
                assert_close(
                    &plane.read_pixels(&fx).expect("readback"),
                    expected_plane,
                    1e-5,
                );
            }
            for (plane, expected_plane) in octave.dog.iter().zip(&expected_octave.dog) {
                assert_close(
                    &plane.read_pixels(&fx).expect("readback"),
                    expected_plane,
                    1e-5,
                );
            }
        }
    });
}

#[test]
fn sift_detect_and_match_match_reference() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        let size = [128, 96];
        let gray = blob_gray(size);
        let image = upload_gray(&fx, &device, &queue, size, &gray);
        let params = SiftParams::new();

        let features = fx
            .cv_sift_detect_and_compute(&image, &params)
            .expect("detect and compute");
        let (expected_keypoints, expected_descriptors) =
            reference::sift_detect_and_compute(&gray, size, &params);
        assert_eq!(
            features.keypoints.len(),
            expected_keypoints.len(),
            "gpu {:?} vs cpu {:?}",
            features.keypoints,
            expected_keypoints
        );
        for (kp, expected) in features.keypoints.iter().zip(&expected_keypoints) {
            assert!((kp.x - expected.x).abs() < 0.05, "{kp:?} vs {expected:?}");
            assert!((kp.y - expected.y).abs() < 0.05, "{kp:?} vs {expected:?}");
            assert!(
                (kp.size - expected.size).abs() < 0.1,
                "{kp:?} vs {expected:?}"
            );
            assert!(
                (kp.response - expected.response).abs() < 1e-4,
                "{kp:?} vs {expected:?}"
            );
            assert_eq!((kp.octave, kp.layer), (expected.octave, expected.layer));
            let angle_diff = (kp.angle - expected.angle).abs();
            assert!(
                angle_diff < 1.0 || angle_diff > 359.0,
                "{kp:?} vs {expected:?}"
            );
        }
        for (descriptor, expected) in features.descriptors.iter().zip(&expected_descriptors) {
            assert_close(descriptor, expected, 2.0);
        }

        // Matching: GPU scan + ratio/cross-check equals the
        // CPU reference, self-match included.
        for (ratio, cross_check) in [(0.8, false), (0.8, true), (1.0, true)] {
            let matches = fx
                .cv_sift_match(
                    &features.descriptors,
                    &features.descriptors,
                    ratio,
                    cross_check,
                )
                .expect("match");
            let expected = reference::sift_match(
                &features.descriptors,
                &features.descriptors,
                ratio,
                cross_check,
            );
            assert_eq!(
                matches.len(),
                expected.len(),
                "ratio={ratio} cross={cross_check}"
            );
            for (m, e) in matches.iter().zip(&expected) {
                assert_eq!((m.query, m.train), (e.query, e.train));
                assert!((m.distance - e.distance).abs() < 1e-3);
            }
        }

        // Invalid parameters are rejected.
        assert!(fx.cv_sift_pyramid(&image, &params.with_layers(0)).is_err());
        assert!(fx.cv_sift_pyramid(&image, &params.with_sigma(0.0)).is_err());
        assert!(
            fx.cv_sift_detect_and_compute(&image, &params.with_edge_threshold(-1.0))
                .is_err()
        );
        assert!(fx.cv_sift_match(&[], &[], f32::NAN, false).is_err());
    });
}
