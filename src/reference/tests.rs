use crate::{Blend, CropRect, Output, ToneMap, Transform};

use super::*;

fn close(a: [f32; 3], b: [f32; 3], tol: f32) {
    for i in 0..3 {
        assert!((a[i] - b[i]).abs() < tol, "{a:?} vs {b:?}");
    }
}

#[test]
fn bt709_limited_white_black() {
    let meta = ColorMeta::bt709_limited();
    let white = yuv_to_working(
        [235.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0],
        meta,
        8,
        WorkingSpace::Linear709,
    );
    close(white, [1.0, 1.0, 1.0], 1e-4);
    let black = yuv_to_working(
        [16.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0],
        meta,
        8,
        WorkingSpace::Linear709,
    );
    close(black, [0.0, 0.0, 0.0], 1e-4);
}

#[test]
fn bt709_red_vector() {
    // BT.709 limited red (255,0,0 in nonlinear RGB): Y=63, Cb=102, Cr=240.
    let meta = ColorMeta::bt709_limited();
    let red = yuv_to_working(
        [63.0 / 255.0, 102.0 / 255.0, 240.0 / 255.0],
        meta,
        8,
        WorkingSpace::Linear709,
    );
    close(red, [1.0, 0.0, 0.0], 0.02);
}

#[test]
fn ycbcr_code_values_bt709_limited() {
    let meta = ColorMeta::bt709_limited();
    // Black / white / red nonlinear RGB -> known limited codes.
    let code = |rgb: [f32; 3]| rgb_to_ycbcr(rgb, meta, 8).map(|v| (v * 255.0).round());
    assert_eq!(code([0.0, 0.0, 0.0]), [16.0, 128.0, 128.0]);
    assert_eq!(code([1.0, 1.0, 1.0]), [235.0, 128.0, 128.0]);
    assert_eq!(code([1.0, 0.0, 0.0]), [63.0, 102.0, 240.0]);
    assert_eq!(code([0.0, 0.0, 1.0]), [32.0, 240.0, 118.0]);
    // Full range: black 0, white 255, chroma centered at 0.5.
    let full = meta.with_range(Range::Full);
    assert_eq!(rgb_to_ycbcr([0.0, 0.0, 0.0], full, 8), [0.0, 0.5, 0.5]);
    assert_eq!(rgb_to_ycbcr([1.0, 1.0, 1.0], full, 8), [1.0, 0.5, 0.5]);
    // 10-bit limited: black 64, white 940, neutral chroma 512.
    let code10 = |rgb: [f32; 3]| rgb_to_ycbcr(rgb, meta, 10).map(|v| (v * 1023.0).round());
    assert_eq!(code10([0.0, 0.0, 0.0]), [64.0, 512.0, 512.0]);
    assert_eq!(code10([1.0, 1.0, 1.0]), [940.0, 512.0, 512.0]);
}

#[test]
fn ycbcr_roundtrip_all_matrices_ranges_bits() {
    for meta in [
        ColorMeta::bt601_limited(),
        ColorMeta::bt709_limited(),
        ColorMeta::bt2020_pq_limited(),
        ColorMeta::bt709_limited().with_range(Range::Full),
    ] {
        for bits in [8, 10] {
            for rgb in [[0.2, 0.5, 0.8], [0.9, 0.1, 0.3], [0.5, 0.5, 0.5]] {
                let back = ycbcr_to_rgb(rgb_to_ycbcr(rgb, meta, bits), meta, bits);
                close(back, rgb, 1e-5);
            }
        }
    }
}

#[test]
fn working_to_ycbcr_roundtrip_and_auto() {
    // Linear 709 gray through BT.709 limited with no tone map,
    // back through the input conversion.
    let meta = ColorMeta::bt709_limited();
    let ycbcr = working_to_ycbcr(
        [0.25, 0.25, 0.25],
        WorkingSpace::Linear709,
        meta,
        8,
        ToneMap::None,
    );
    let back = yuv_to_working(ycbcr, meta, 8, WorkingSpace::Linear709);
    close(back, [0.25, 0.25, 0.25], 1e-4);
    // Auto = ACES for SDR transfer, none for PQ.
    let rgb = [0.8, 0.4, 0.2];
    assert_eq!(
        working_to_ycbcr(rgb, WorkingSpace::Linear709, meta, 8, ToneMap::Auto),
        working_to_ycbcr(rgb, WorkingSpace::Linear709, meta, 8, ToneMap::Aces)
    );
    let pq = ColorMeta::bt2020_pq_limited();
    assert_eq!(
        working_to_ycbcr(rgb, WorkingSpace::Linear2020, pq, 10, ToneMap::Auto),
        working_to_ycbcr(rgb, WorkingSpace::Linear2020, pq, 10, ToneMap::None)
    );
    // PQ white at working 1.0 (1000 nits): Y10 limited code for
    // PQ signal ~0.7518 is 64 + 876 * 0.7518 = 723.
    let white = working_to_ycbcr(
        [1.0, 1.0, 1.0],
        WorkingSpace::Linear2020,
        pq,
        10,
        ToneMap::None,
    );
    assert!(white[0].mul_add(1023.0, -723.0).abs() < 1.5, "{white:?}");
    assert!(white[1].mul_add(1023.0, -512.0).abs() < 0.5, "{white:?}");
}

#[test]
fn from_linear_inverts_to_linear() {
    for transfer in [Transfer::Bt709, Transfer::Srgb, Transfer::Hlg] {
        for v in [0.0, 0.01, 0.18, 0.5, 1.0] {
            let back = to_linear(from_linear([v, v, v], transfer), transfer);
            close(back, [v, v, v], 1e-5);
        }
    }
    // PQ uses working scale: 1.0 = 1000 nits = 0.1 in to_linear.
    let encoded = from_linear([1.0, 1.0, 1.0], Transfer::Pq);
    close(encoded, [0.7518, 0.7518, 0.7518], 1e-3);
    close(to_linear(encoded, Transfer::Pq), [0.1, 0.1, 0.1], 1e-4);
}

#[test]
fn chroma_downsample_follows_siting() {
    // 2x2 block, chroma ramp: Cb = x, Cr = y (pixel centers).
    let pixels = [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    // TopLeft samples pixel (0,0) exactly; Center averages all
    // four; Left averages the left column.
    assert_eq!(
        downsample_chroma(&pixels, [2, 2], [0, 0], ChromaSiting::TopLeft),
        [0.0, 0.0]
    );
    assert_eq!(
        downsample_chroma(&pixels, [2, 2], [0, 0], ChromaSiting::Center),
        [0.5, 0.5]
    );
    assert_eq!(
        downsample_chroma(&pixels, [2, 2], [0, 0], ChromaSiting::Left),
        [0.0, 0.5]
    );
    assert_eq!(
        downsample_chroma(&pixels, [2, 2], [0, 0], ChromaSiting::Bottom),
        [0.5, 1.0]
    );
}

#[test]
fn pq_roundtrip_via_encode() {
    // Linear 2020 gray 1.0 (=1000 nits) encodes to PQ ~0.7518.
    let encoded = encode(
        [1.0, 1.0, 1.0],
        WorkingSpace::Linear2020,
        Output::HdrPq,
        ToneMap::None,
    );
    close(encoded, [0.7518, 0.7518, 0.7518], 1e-3);
    let back = to_linear(encoded, Transfer::Pq);
    close(back, [0.1, 0.1, 0.1], 1e-4);
}

#[test]
fn encode_auto_tone_map_matches_output() {
    let rgb = [0.8, 0.4, 0.2];
    for (output, explicit) in [
        (Output::SdrSrgb, ToneMap::Aces),
        (Output::SdrBt709, ToneMap::Aces),
        (Output::SdrSrgbLimited, ToneMap::Aces),
        (Output::SdrBt709Limited, ToneMap::Aces),
        (Output::HdrPq, ToneMap::None),
        (Output::HdrHlg, ToneMap::None),
    ] {
        assert_eq!(
            encode(rgb, WorkingSpace::Linear709, output, ToneMap::Auto),
            encode(rgb, WorkingSpace::Linear709, output, explicit),
            "{output:?}"
        );
    }
}

#[test]
fn bt709_and_limited_encode_code_values() {
    let black = [0.0, 0.0, 0.0];
    let white = [1.0, 1.0, 1.0];
    // Full-range BT.709: black 0, white 1, mid follows the OETF
    // and round-trips through `to_linear`.
    close(
        encode(
            black,
            WorkingSpace::Linear709,
            Output::SdrBt709,
            ToneMap::None,
        ),
        black,
        1e-6,
    );
    close(
        encode(
            white,
            WorkingSpace::Linear709,
            Output::SdrBt709,
            ToneMap::None,
        ),
        white,
        1e-6,
    );
    let mid = encode(
        [0.18, 0.5, 0.01],
        WorkingSpace::Linear709,
        Output::SdrBt709,
        ToneMap::None,
    );
    close(to_linear(mid, Transfer::Bt709), [0.18, 0.5, 0.01], 1e-5);
    // BT.709 transfer differs from sRGB at mid gray (darker here).
    let srgb_mid = encode(
        [0.18; 3],
        WorkingSpace::Linear709,
        Output::SdrSrgb,
        ToneMap::None,
    );
    assert!(mid[0] < srgb_mid[0], "{mid:?} vs {srgb_mid:?}");
    // Limited range: black at 16/255, white at 235/255, and
    // nothing outside that band even for out-of-range input.
    for output in [Output::SdrSrgbLimited, Output::SdrBt709Limited] {
        close(
            encode(black, WorkingSpace::Linear709, output, ToneMap::None),
            [16.0 / 255.0; 3],
            1e-6,
        );
        close(
            encode(white, WorkingSpace::Linear709, output, ToneMap::None),
            [235.0 / 255.0; 3],
            1e-6,
        );
        for v in [-1.0, 0.0, 0.25, 0.5, 1.0, 4.0] {
            let out = encode([v; 3], WorkingSpace::Linear709, output, ToneMap::None);
            assert!(
                out.iter()
                    .all(|c| (16.0 / 255.0..=235.0 / 255.0).contains(c)),
                "{output:?} at {v}: {out:?}"
            );
        }
    }
    // Limited is exactly the full-range value scaled into band.
    let full = encode(
        [0.18, 0.5, 0.01],
        WorkingSpace::Linear709,
        Output::SdrBt709,
        ToneMap::None,
    );
    let limited = encode(
        [0.18, 0.5, 0.01],
        WorkingSpace::Linear709,
        Output::SdrBt709Limited,
        ToneMap::None,
    );
    close(
        limited,
        full.map(|v| 219.0f32.mul_add(v, 16.0) / 255.0),
        1e-6,
    );
}

#[test]
fn tone_map_monotonic_and_bounded() {
    for op in [ToneMap::Aces, ToneMap::AgX] {
        let mut prev = -1.0;
        for i in 0i16..=20 {
            let v = f32::from(i) * 0.5;
            let out = tone_map([v, v, v], op)[0];
            assert!(out >= prev, "{op:?} not monotonic at {v}");
            assert!(out < 1.05, "{op:?} unbounded at {v}: {out}");
            prev = out;
        }
    }
}

#[test]
fn blend_modes() {
    let dst = [0.2, 0.4, 0.6, 1.0];
    let src = [0.5, 0.5, 0.5, 1.0];
    assert_eq!(blend(dst, src, Blend::Normal, 1.0), [0.5, 0.5, 0.5, 1.0]);
    let screen = blend(dst, src, Blend::Screen, 1.0);
    close([screen[0], screen[1], screen[2]], [0.6, 0.7, 0.8], 1e-6);
    let masked = blend(dst, [0.0, 0.0, 0.0, 0.5], Blend::AlphaMask, 1.0);
    assert_eq!(masked[3], 0.5);
}
#[test]
fn chroma_siting_offsets_and_positions() {
    // H.273 types 0-5 in declaration order.
    let all = [
        (ChromaSiting::Left, [0.5, 1.0]),
        (ChromaSiting::Center, [1.0, 1.0]),
        (ChromaSiting::TopLeft, [0.5, 0.5]),
        (ChromaSiting::Top, [1.0, 0.5]),
        (ChromaSiting::BottomLeft, [0.5, 1.5]),
        (ChromaSiting::Bottom, [1.0, 1.5]),
    ];
    for (siting, offset) in all {
        assert_eq!(siting.offset(), offset, "{siting:?}");
        // At the sited center of block (0,0) the chroma position
        // is texel (0,0)'s center; one block over it is (1,1)'s.
        assert_eq!(chroma_sample_pos(offset, siting), [0.5, 0.5]);
        assert_eq!(
            chroma_sample_pos([offset[0] + 2.0, offset[1] + 2.0], siting),
            [1.5, 1.5]
        );
    }
    assert_eq!(ChromaSiting::default(), ChromaSiting::Left);
}

#[test]
fn chroma_bilinear_depends_on_siting() {
    // 2x1 chroma plane, values 0 and 1: at luma x=1.5 (center
    // of the second luma column) Left siting (chroma centered
    // at x=0.5 and 2.5) interpolates halfway, Center siting
    // (centered at x=1.0 and 3.0) a quarter of the way.
    let plane = [0.0f32, 1.0];
    let left = sample_bilinear_plane(
        &plane,
        [2, 1],
        chroma_sample_pos([1.5, 0.5], ChromaSiting::Left),
    );
    let center = sample_bilinear_plane(
        &plane,
        [2, 1],
        chroma_sample_pos([1.5, 0.5], ChromaSiting::Center),
    );
    assert!((left - 0.5).abs() < 1e-6, "{left}");
    assert!((center - 0.25).abs() < 1e-6, "{center}");
    // Edge clamp: far outside returns the edge texel.
    assert_eq!(sample_bilinear_plane(&plane, [2, 1], [-10.0, 0.5]), 0.0);
    assert_eq!(sample_bilinear_plane(&plane, [2, 1], [10.0, 0.5]), 1.0);
}

#[test]
fn layer_placement_is_actual_size_not_frame_stretch() {
    // 4x4 source in a larger frame: identity covers only 4x4 pixels.
    let t = Transform::identity();
    assert_eq!(layer_source_pos([3.5, 3.5], t, [4, 4]), Some([3.5, 3.5]));
    assert_eq!(layer_source_pos([4.5, 0.5], t, [4, 4]), None);
    assert_eq!(layer_source_pos([0.5, 10.5], t, [4, 4]), None);
}

#[test]
fn layer_anchor_crop_and_flip() {
    // Crop the center 2x2 of a 4x4 source, scale 2x, anchor at the
    // crop center landing on frame (10, 10): covers 8..12 both axes.
    let t = Transform {
        translate: [10.0, 10.0],
        scale: [2.0, 2.0],
        rotation: 0.0,
        anchor: [1.0, 1.0],
        crop: Some(CropRect::new([1.0, 1.0], [2.0, 2.0])),
    };
    assert_eq!(
        layer_source_pos([10.5, 10.5], t, [4, 4]),
        Some([2.25, 2.25])
    );
    assert_eq!(layer_source_pos([7.5, 10.5], t, [4, 4]), None);
    assert!(layer_source_pos([8.5, 10.5], t, [4, 4]).is_some());
    assert!(layer_source_pos([11.5, 10.5], t, [4, 4]).is_some());
    assert_eq!(layer_source_pos([12.5, 10.5], t, [4, 4]), None);
    // Negative scale flips about the anchor (top-left here).
    let flip = Transform {
        translate: [4.0, 0.0],
        scale: [-1.0, 1.0],
        ..Transform::identity()
    };
    assert_eq!(layer_source_pos([0.5, 0.5], flip, [4, 4]), Some([3.5, 0.5]));
    assert_eq!(layer_source_pos([3.5, 0.5], flip, [4, 4]), Some([0.5, 0.5]));
}

#[test]
fn layer_fit_preserves_aspect() {
    // 4x2 into 8x8: contain scales 2x (8x4, centered), cover 4x.
    let contain = Transform::fit_contain([8, 8], [4.0, 2.0]);
    assert_eq!(contain.scale, [2.0, 2.0]);
    assert_eq!(contain.translate, [4.0, 4.0]);
    assert_eq!(contain.anchor, [2.0, 1.0]);
    assert!(layer_source_pos([0.5, 2.5], contain, [4, 2]).is_some());
    assert_eq!(layer_source_pos([0.5, 1.5], contain, [4, 2]), None);
    let cover = Transform::fit_cover([8, 8], [4.0, 2.0]);
    assert_eq!(cover.scale, [4.0, 4.0]);
    assert!(layer_source_pos([0.5, 0.5], cover, [4, 2]).is_some());
    assert!(layer_source_pos([7.5, 7.5], cover, [4, 2]).is_some());
}
