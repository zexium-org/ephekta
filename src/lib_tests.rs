use crate::{
    ChromaSiting, ColorMeta, FrameDesc, HdrMetadata, MasteringDisplay, Matrix, Output,
    PlanarOutputDesc, Primaries, Range, ToneMap, Transfer, Transform, VideoFormat, WorkingSpace,
    layer_dispatch_rect, planar_plane_layout, planar_plane_mode, validate_planar_size,
};
use ngpu::api::resource::TextureFormat;

#[cfg(test)]
use crate::*;

#[test]
fn color_meta_presets() {
    assert_eq!(ColorMeta::bt709_limited().range, Range::Limited);
    assert_eq!(
        Output::Linear.meta(WorkingSpace::Linear709),
        ColorMeta::linear709()
    );
    assert_eq!(Transform::identity().scale, [1.0, 1.0]);
}

#[test]
fn hdr_output_meta_is_full_range_rgb() {
    // The output pass writes full-range RGB texels; declaring a
    // limited-range YCbCr signal made receivers shift the colors.
    for (output, preset) in [
        (Output::HdrPq, ColorMeta::bt2020_pq_full()),
        (Output::HdrHlg, ColorMeta::bt2020_hlg_full()),
    ] {
        let meta = output.meta(WorkingSpace::Linear709);
        assert_eq!(meta, preset);
        assert_eq!(meta.range, Range::Full);
        assert_eq!(meta.matrix, Matrix::Identity);
        assert_eq!(meta.primaries, Primaries::Bt2020);
    }
    // The limited preset stays for YCbCr video input.
    assert_eq!(ColorMeta::bt2020_pq_limited().range, Range::Limited);
    assert_eq!(ColorMeta::bt2020_pq_limited().matrix, Matrix::Bt2020Ncl);
}

#[test]
fn chroma_siting_presets_and_hdr_roundtrip() {
    assert_eq!(ColorMeta::bt601_limited().chroma_siting, ChromaSiting::Left);
    assert_eq!(ColorMeta::bt709_limited().chroma_siting, ChromaSiting::Left);
    assert_eq!(
        ColorMeta::bt2020_pq_limited().chroma_siting,
        ChromaSiting::TopLeft
    );
    assert_eq!(ColorMeta::srgb_full().hdr, None);
    let hdr = HdrMetadata::new()
        .with_mastering(MasteringDisplay::dci_p3_d65(1000.0, 0.0001))
        .with_max_cll(800.0)
        .with_max_fall(200.0);
    assert!(!hdr.is_empty());
    assert!(HdrMetadata::new().is_empty());
    let meta = ColorMeta::bt2020_pq_limited()
        .with_chroma_siting(ChromaSiting::Center)
        .with_hdr(Some(hdr));
    assert_eq!(meta.chroma_siting, ChromaSiting::Center);
    assert_eq!(meta.hdr, Some(hdr));
    assert_eq!(hdr.mastering.map(|m| m.white_point), Some([0.3127, 0.3290]));
    assert_eq!(FrameDesc::new([1, 1]).hdr, None);
    assert_eq!(FrameDesc::new([1, 1]).with_hdr(hdr).hdr, Some(hdr));
}

#[test]
fn sdr_output_meta_matches_written_signal() {
    for (output, preset, range, transfer) in [
        (
            Output::SdrSrgb,
            ColorMeta::srgb_full(),
            Range::Full,
            Transfer::Srgb,
        ),
        (
            Output::SdrBt709,
            ColorMeta::bt709_rgb_full(),
            Range::Full,
            Transfer::Bt709,
        ),
        (
            Output::SdrSrgbLimited,
            ColorMeta::srgb_limited(),
            Range::Limited,
            Transfer::Srgb,
        ),
        (
            Output::SdrBt709Limited,
            ColorMeta::bt709_rgb_limited(),
            Range::Limited,
            Transfer::Bt709,
        ),
    ] {
        let meta = output.meta(WorkingSpace::Linear2020);
        assert_eq!(meta, preset, "{output:?}");
        assert_eq!(meta.range, range, "{output:?}");
        assert_eq!(meta.transfer, transfer, "{output:?}");
        // RGB texels, never a YCbCr matrix.
        assert_eq!(meta.matrix, Matrix::Identity, "{output:?}");
    }
    assert_eq!(
        Output::SdrBt709.meta(WorkingSpace::Linear709).primaries,
        Primaries::Bt709
    );
    // The YCbCr input preset is untouched.
    assert_eq!(ColorMeta::bt709_limited().matrix, Matrix::Bt709);
}

#[test]
fn tone_map_auto_resolves_by_output() {
    assert_eq!(ToneMap::Auto.resolve(Output::SdrSrgb), ToneMap::Aces);
    for output in [
        Output::SdrBt709,
        Output::SdrSrgbLimited,
        Output::SdrBt709Limited,
    ] {
        assert_eq!(ToneMap::Auto.resolve(output), ToneMap::Aces);
    }
    assert_eq!(ToneMap::Auto.resolve(Output::HdrPq), ToneMap::None);
    assert_eq!(ToneMap::Auto.resolve(Output::HdrHlg), ToneMap::None);
    assert_eq!(ToneMap::Auto.resolve(Output::Linear), ToneMap::None);
    // Explicit operators are respected on every output.
    assert_eq!(ToneMap::Aces.resolve(Output::HdrPq), ToneMap::Aces);
    assert_eq!(ToneMap::None.resolve(Output::SdrSrgb), ToneMap::None);
    assert_eq!(FrameDesc::new([1, 1]).tone_map, ToneMap::Auto);
    assert_eq!(ToneMap::default(), ToneMap::Auto);
}

#[test]
fn planar_desc_presets_and_validation() {
    assert_eq!(PlanarOutputDesc::nv12_bt709_limited().bits(), 8);
    assert_eq!(PlanarOutputDesc::yuv420p_bt709_limited().bits(), 8);
    assert_eq!(PlanarOutputDesc::p010_bt2020_pq_limited().bits(), 10);
    assert_eq!(
        PlanarOutputDesc::p010_bt2020_pq_limited().meta,
        ColorMeta::bt2020_pq_limited()
    );
    assert!(PlanarOutputDesc::nv12_bt709_limited().validate().is_ok());
    assert!(
        PlanarOutputDesc::new(VideoFormat::Nv12, ColorMeta::srgb_full())
            .validate()
            .is_err()
    );
    assert!(
        PlanarOutputDesc::new(
            VideoFormat::Nv12,
            ColorMeta::bt709_limited().with_transfer(Transfer::Linear),
        )
        .validate()
        .is_err()
    );
    // Layout: half-resolution chroma, packed P010 first.
    let layout = planar_plane_layout(VideoFormat::P010, [1920, 1080]);
    assert_eq!(layout[0].0, [1920, 1080]);
    assert_eq!(layout[1].0, [960, 540]);
    assert_eq!(layout[0].1[0], TextureFormat::Rg8Unorm);
    assert_eq!(planar_plane_layout(VideoFormat::Yuv420p, [4, 4]).len(), 3);
    assert_eq!(
        planar_plane_mode(VideoFormat::P010, 1, TextureFormat::Rg16Unorm),
        7
    );
    assert_eq!(
        planar_plane_mode(VideoFormat::Nv12, 1, TextureFormat::Rg8Unorm),
        1
    );
    assert!(validate_planar_size([4, 4]).is_ok());
    assert!(validate_planar_size([5, 4]).is_err());
}

#[test]
fn layer_dispatch_rect_clamps_to_transformed_crop() {
    // Identity 8x8 layer in a 64x48 frame: rect is the layer
    // plus the one-pixel pad, clamped at the frame edge.
    assert_eq!(
        layer_dispatch_rect(Transform::identity(), [8.0, 8.0], [64, 48]),
        Some([0, 0, 9, 9])
    );
    // Offset layer: dispatch follows the placement, not the
    // whole frame.
    let moved = Transform::identity().with_translate([40.0, 30.0]);
    assert_eq!(
        layer_dispatch_rect(moved, [8.0, 8.0], [64, 48]),
        Some([39, 29, 10, 10])
    );
    // Negative scale flips about the anchor (translate point).
    let flipped = Transform::identity()
        .with_translate([32.0, 24.0])
        .with_scale([-1.0, 1.0]);
    assert_eq!(
        layer_dispatch_rect(flipped, [8.0, 8.0], [64, 48]),
        Some([23, 23, 10, 10])
    );
    // 90-degree rotation about the anchor swaps the extents.
    let rotated = Transform::identity()
        .with_translate([32.0, 24.0])
        .with_rotation(std::f32::consts::FRAC_PI_2);
    let rect = layer_dispatch_rect(rotated, [16.0, 4.0], [64, 48]).expect("rect");
    // Extents swap (4 wide, 16 tall) plus padding; f32
    // cos(pi/2) != 0 may widen the box by one more pixel.
    assert!((6..=7).contains(&rect[2]), "{rect:?}");
    assert!((18..=19).contains(&rect[3]), "{rect:?}");
    // Partially off-frame clamps; fully off-frame is None.
    let partial = Transform::identity().with_translate([-4.0, 44.0]);
    assert_eq!(
        layer_dispatch_rect(partial, [8.0, 8.0], [64, 48]),
        Some([0, 43, 5, 5])
    );
    let off = Transform::identity().with_translate([1000.0, 0.0]);
    assert_eq!(layer_dispatch_rect(off, [8.0, 8.0], [64, 48]), None);
    let off_neg = Transform::identity().with_translate([-100.0, -100.0]);
    assert_eq!(layer_dispatch_rect(off_neg, [8.0, 8.0], [64, 48]), None);
    // Extreme finite transforms clamp instead of overflowing.
    let huge = Transform::identity()
        .with_translate([1.0e30, 0.0])
        .with_scale([1.0e20, 1.0]);
    assert_eq!(layer_dispatch_rect(huge, [8.0, 8.0], [64, 48]), None);
    // A frame-filling layer covers the whole frame.
    assert_eq!(
        layer_dispatch_rect(Transform::identity(), [64.0, 48.0], [64, 48]),
        Some([0, 0, 64, 48])
    );
}

#[test]
fn composite_params_use_buffer_not_user_words() {
    // 26 layer words exceed ngpu's 8 push-constant user slots;
    // as entry scalars they generated undefined `_uw8`..`_uw16`.
    let source = include_str!("shader/composite.slang");
    assert!(source.contains("BufRO<uint> params"));
    assert!(!source.contains("uint width, uint height"));
}
