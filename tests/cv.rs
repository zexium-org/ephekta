//! CV foundation tests: GPU gray / resize / pyramid against the
//! CPU reference in `ephekta::cv::reference`. Skipped without an
//! adapter and on the Apple Paravirtual device (see
//! `tests/common`); CI sets `EPHEKTA_REQUIRE_GPU=1`.

use ephekta::Ephekta;
use ephekta::cv::reference;
use ephekta::ngpu::api::{
    Device, Queue, Texture, TextureDataLayout, TextureDesc, TextureFlags, TextureFormat,
    TextureKind,
};

mod common;

use common::gpu;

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

fn upload(device: &Device, queue: &Queue, size: [u32; 2], pixels: &[[f32; 4]]) -> Texture {
    let texture = device
        .create_texture(&TextureDesc {
            label: Some("ephekta-cv-test-pattern"),
            width: size[0],
            height: size[1],
            format: TextureFormat::Rgba32Float,
            kind: TextureKind::DirectInterpolated,
            flags: TextureFlags::COPY_SRC,
            mip_levels: 1,
        })
        .expect("texture");
    let mut raw = Vec::with_capacity(pixels.len() * 16);
    for px in pixels {
        for v in px {
            raw.extend_from_slice(&v.to_le_bytes());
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
    let Some((device, queue)) = gpu() else { return };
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
}
