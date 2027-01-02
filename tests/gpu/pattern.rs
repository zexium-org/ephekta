use super::*;

/// Non-uniform pattern: x/y gradients plus a checker in blue, so a
/// shifted, flipped, or transposed sample cannot accidentally match.
/// Alpha varies too unless the caller overwrites it.
#[expect(clippy::cast_precision_loss)]
fn pattern_pixels(size: [u32; 2]) -> Vec<[f32; 4]> {
    let mut pixels = Vec::with_capacity((size[0] * size[1]) as usize);
    for y in 0..size[1] {
        for x in 0..size[0] {
            pixels.push([
                x as f32 / (size[0] - 1).max(1) as f32 * 0.9,
                y as f32 / (size[1] - 1).max(1) as f32 * 0.9,
                if (x + y) % 2 == 0 { 0.75 } else { 0.15 },
                0.25 + 0.75 * ((x * 3 + y * 5) % 7) as f32 / 6.0,
            ]);
        }
    }
    pixels
}

fn assert_pixels_close(actual: &[[f32; 4]], expected: &[[f32; 4]], tol: f32, context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        for c in 0..4 {
            assert!(
                (a[c] - e[c]).abs() < tol,
                "{context}: pixel {i} channel {c}: {a:?} vs {e:?}"
            );
        }
    }
}

/// CPU mirror of the composite shader's bilinear sample, including
/// clamping the sample position to the crop edge so taps do not
/// bleed outside the crop.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
fn bilinear_sample(pixels: &[[f32; 4]], size: [u32; 2], pos: [f32; 2], crop: CropRect) -> [f32; 4] {
    let clamped = [
        pos[0].clamp(crop.origin[0] + 0.5, crop.origin[0] + crop.size[0] - 0.5),
        pos[1].clamp(crop.origin[1] + 0.5, crop.origin[1] + crop.size[1] - 0.5),
    ];
    let base = [
        (clamped[0] - 0.5).floor() + 0.5,
        (clamped[1] - 0.5).floor() + 0.5,
    ];
    let frac = [clamped[0] - base[0], clamped[1] - base[1]];
    let origin = [(base[0] - 0.5) as i32, (base[1] - 0.5) as i32];
    let tap = |dx: i32, dy: i32| {
        let x = (origin[0] + dx).clamp(0, size[0] as i32 - 1) as u32;
        let y = (origin[1] + dy).clamp(0, size[1] as i32 - 1) as u32;
        pixels[(y * size[0] + x) as usize]
    };
    let (a, b, c, d) = (tap(0, 0), tap(1, 0), tap(0, 1), tap(1, 1));
    let mut out = [0.0; 4];
    for i in 0..4 {
        let top = (b[i] - a[i]).mul_add(frac[0], a[i]);
        let bottom = (d[i] - c[i]).mul_add(frac[0], c[i]);
        out[i] = (bottom - top).mul_add(frac[1], top);
    }
    out
}

#[test]
fn odd_size_gradient_checker_matches_reference() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        // Odd frame and source size: dispatch bounds, row pitch, and
        // readback all see non-multiple-of-anything extents.
        let size = [63, 47];
        let src = pattern_pixels(size);
        let texture = pattern_texture(&device, &queue, size, &src);
        let mut frame = fx.begin(linear_desc(size)).expect("begin");
        frame
            .layer(
                LayerSource::Rgba(&texture),
                ColorMeta::linear709(),
                Transform::identity(),
                Blend::Normal,
                1.0,
            )
            .expect("layer");
        let out = frame.finish().expect("finish");
        assert_eq!(out.size(), size);
        let pixels = out.read_pixels(&fx).expect("readback");
        // Identity placement samples texel centers exactly; the only
        // transform is Normal blending over transparent black.
        let expected: Vec<[f32; 4]> = src
            .iter()
            .map(|px| reference::blend([0.0; 4], *px, Blend::Normal, 1.0))
            .collect();
        assert_pixels_close(&pixels, &expected, 2e-3, "odd size 63x47");
    });
}

#[test]
#[expect(clippy::cast_precision_loss)]
fn rotated_layer_matches_reference() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        // 8x4 source rotated 90 degrees into a 4x8 frame. The chosen
        // translate/anchor land every destination pixel center exactly
        // on a source texel center: dst (x, y) samples src (y, 3 - x).
        let src_size = [8, 4];
        let mut src = pattern_pixels(src_size);
        for px in &mut src {
            px[3] = 1.0;
        }
        let texture = pattern_texture(&device, &queue, src_size, &src);
        let transform = Transform::identity()
            .with_translate([4.0, 0.0])
            .with_rotation(std::f32::consts::FRAC_PI_2);
        let mut frame = fx.begin(linear_desc([4, 8])).expect("begin");
        frame
            .layer(
                LayerSource::Rgba(&texture),
                ColorMeta::linear709(),
                transform,
                Blend::Normal,
                1.0,
            )
            .expect("layer");
        let out = frame.finish().expect("finish");
        let pixels = out.read_pixels(&fx).expect("readback");
        let mut expected = Vec::with_capacity(32);
        for y in 0..8u32 {
            for x in 0..4u32 {
                // Cross-check the exact mapping through the reference
                // placement function, not just the hand-derived indices.
                let pos = reference::layer_source_pos(
                    [x as f32 + 0.5, y as f32 + 0.5],
                    transform,
                    src_size,
                )
                .expect("rotated layer covers the whole frame");
                assert!(
                    (pos[0] - (y as f32 + 0.5)).abs() < 1e-5
                        && (pos[1] - (3.0 - x as f32 + 0.5)).abs() < 1e-5,
                    "dst ({x}, {y}) -> {pos:?}"
                );
                expected.push(src[((3 - x) * 8 + y) as usize]);
            }
        }
        assert_pixels_close(&pixels, &expected, 2e-3, "rotated 90 degrees");
    });
}

#[test]
fn all_blend_modes_match_reference() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        // Odd size and non-uniform dst/src patterns with varying alpha,
        // so every blend formula is checked per pixel, not at one point.
        let size = [17, 13];
        let dst_src = pattern_pixels(size);
        let mut src_src = pattern_pixels(size);
        // Decorrelate src from dst: reverse the pattern and rescale.
        src_src.reverse();
        for px in &mut src_src {
            px[0] = 0.9 - px[0];
            px[1] *= 0.5;
        }
        let dst_tex = pattern_texture(&device, &queue, size, &dst_src);
        let src_tex = pattern_texture(&device, &queue, size, &src_src);
        for mode in [
            Blend::Normal,
            Blend::Add,
            Blend::Screen,
            Blend::Multiply,
            Blend::Overlay,
            Blend::Lighten,
            Blend::Darken,
            Blend::AlphaMask,
            Blend::LumaMask,
        ] {
            let mut frame = fx.begin(linear_desc(size)).expect("begin");
            frame
                .layer(
                    LayerSource::Rgba(&dst_tex),
                    ColorMeta::linear709(),
                    Transform::identity(),
                    Blend::Normal,
                    1.0,
                )
                .expect("dst layer");
            frame
                .layer(
                    LayerSource::Rgba(&src_tex),
                    ColorMeta::linear709(),
                    Transform::identity(),
                    mode,
                    0.75,
                )
                .expect("src layer");
            let out = frame.finish().expect("finish");
            let pixels = out.read_pixels(&fx).expect("readback");
            let expected: Vec<[f32; 4]> = dst_src
                .iter()
                .zip(&src_src)
                .map(|(dst, src)| {
                    // The first layer lands on transparent black first.
                    let base = reference::blend([0.0; 4], *dst, Blend::Normal, 1.0);
                    reference::blend(base, *src, mode, 0.75)
                })
                .collect();
            assert_pixels_close(&pixels, &expected, 5e-3, &format!("blend {mode:?}"));
        }
    });
}

#[test]
fn crop_anchor_negative_scale_matches_reference() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        // Crop the center 4x3 of an 8x6 pattern, flip horizontally with
        // a negative x scale, upscale 2x, and anchor the crop center on
        // the frame center. Sample positions fall between texels, so
        // this also checks bilinear filtering and crop-edge clamping.
        let src_size = [8, 6];
        let mut src = pattern_pixels(src_size);
        for px in &mut src {
            px[3] = 1.0;
        }
        let texture = pattern_texture(&device, &queue, src_size, &src);
        let crop = CropRect::new([2.0, 1.0], [4.0, 3.0]);
        let transform = Transform::identity()
            .with_translate([8.0, 6.0])
            .with_scale([-2.0, 2.0])
            .with_anchor([2.0, 1.5])
            .with_crop(crop);
        let frame_size = [16, 12];
        let mut frame = fx.begin(linear_desc(frame_size)).expect("begin");
        frame
            .layer(
                LayerSource::Rgba(&texture),
                ColorMeta::linear709(),
                transform,
                Blend::Normal,
                1.0,
            )
            .expect("layer");
        let out = frame.finish().expect("finish");
        let pixels = out.read_pixels(&fx).expect("readback");
        let mut expected = Vec::with_capacity((frame_size[0] * frame_size[1]) as usize);
        let mut covered = 0usize;
        for y in 0..frame_size[1] {
            for x in 0..frame_size[0] {
                #[expect(clippy::cast_precision_loss)]
                let center = [x as f32 + 0.5, y as f32 + 0.5];
                match reference::layer_source_pos(center, transform, src_size) {
                    Some(pos) => {
                        covered += 1;
                        expected.push(bilinear_sample(&src, src_size, pos, crop));
                    }
                    None => expected.push([0.0; 4]),
                }
            }
        }
        // 4x3 crop at 2x scale covers exactly 8x6 frame pixels; the
        // rest must stay transparent.
        assert_eq!(covered, 48);
        assert_pixels_close(&pixels, &expected, 2e-3, "crop+anchor+negative scale");
    });
}
