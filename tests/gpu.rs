//! GPU pixel tests against the CPU reference (`ephekta::reference`).
//! Skipped without an adapter and on the Apple Paravirtual device
//! (see `tests/common`); CI sets `EPHEKTA_REQUIRE_GPU=1`.

#![cfg_attr(
    target_os = "linux",
    expect(
        clippy::duplicate_mod,
        reason = "each lavapipe-included test file declares `mod common`"
    )
)]

use std::time::Duration;

use ephekta::ngpu::api::{
    Device, NgpuError, Queue, RuntimeFeatures, Texture, TextureDataLayout, TextureDesc,
    TextureFlags, TextureFormat, TextureKind,
};

mod common;

// The lavapipe CI job runs only `--test gpu` (on Linux), so pull the
// other GPU test files in as modules there; otherwise post, lighting,
// phase 6, and history-reset tests never run on lavapipe. The Linux
// gate keeps Windows/macOS from running them twice, since their own
// test binaries already run there. On plain Linux without an adapter
// the included copies skip like the originals.
#[cfg(target_os = "linux")]
#[path = "frame_stats.rs"]
mod frame_stats;
#[cfg(target_os = "linux")]
#[path = "history_reset.rs"]
mod history_reset;
#[cfg(target_os = "linux")]
#[path = "lighting.rs"]
mod lighting;
#[cfg(target_os = "linux")]
#[path = "phase6.rs"]
mod phase6;
#[cfg(target_os = "linux")]
#[path = "post.rs"]
mod post;

use common::gpu;
use ephekta::reference;
use ephekta::{
    Blend, ChromaSiting, ColorMeta, CropRect, Ephekta, Error, ExternalHandle, FrameDesc,
    HdrMetadata, ImportedFrame, ImportedTexture, LayerSource, Light, LightingOptions, LitQuad,
    MasteringDisplay, Output, PlanarOutputDesc, PlanarVideoFrame, Range, ShadowMode, ToneMap,
    Transform, VideoFormat, WorkingSpace,
};

fn linear_desc(size: [u32; 2]) -> FrameDesc {
    FrameDesc::new(size)
        .with_output(Output::Linear)
        .with_tone_map(ToneMap::None)
}

fn assert_close(actual: [f32; 4], expected: [f32; 3], tol: f32) {
    for i in 0..3 {
        assert!(
            (actual[i] - expected[i]).abs() < tol,
            "channel {i}: {actual:?} vs {expected:?}"
        );
    }
}

#[test]
fn empty_frame_is_transparent_black() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    let frame = fx.begin(linear_desc([64, 64])).expect("begin");
    assert_eq!(frame.layer_count(), 0);
    let out = frame.finish().expect("finish");
    assert_eq!(out.size(), [64, 64]);
    assert_eq!(out.meta(), ColorMeta::linear709());
    let pixels = out.read_pixels(&fx).expect("readback");
    assert_eq!(pixels.len(), 64 * 64);
    assert!(pixels.iter().all(|p| *p == [0.0, 0.0, 0.0, 0.0]));
}

#[test]
fn pipelines_are_lazy_and_shared_between_instances() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    let cache = fx.pipeline_cache();
    // Construction compiles nothing.
    assert_eq!(cache.created_count(), 0);
    assert!(cache.pipeline_count() > 2);
    // An empty linear frame needs only the clear pipeline; the
    // geometry/lighting/post/temporal shaders stay uncompiled.
    let out = fx
        .begin(linear_desc([16, 16]))
        .expect("begin")
        .finish()
        .expect("finish");
    assert_eq!(cache.created_count(), 1);
    // Readback compiles exactly one more.
    let pixels = out.read_pixels(&fx).expect("readback");
    assert!(pixels.iter().all(|p| *p == [0.0, 0.0, 0.0, 0.0]));
    assert_eq!(cache.created_count(), 2);
    // A second instance sharing the cache reuses both pipelines
    // instead of recompiling them.
    let export = Ephekta::with_pipeline_cache(
        &device,
        &queue,
        ephekta::DEFAULT_POOL_BUDGET,
        fx.pipeline_cache(),
    );
    let out = export
        .begin(linear_desc([16, 16]))
        .expect("begin")
        .finish()
        .expect("finish");
    let _ = out.read_pixels(&export).expect("readback");
    assert_eq!(cache.created_count(), 2);
    // A fresh instance without sharing starts from zero again.
    let fresh = Ephekta::new(&device, &queue).expect("ephekta");
    assert_eq!(fresh.pipeline_cache().created_count(), 0);
}

#[test]
fn finish_is_async_and_fence_orders_frames() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    // Two frames in flight without waiting between them.
    let first = fx
        .begin(linear_desc([64, 64]))
        .expect("begin")
        .finish()
        .expect("finish first");
    let second = fx
        .begin(linear_desc([64, 64]))
        .expect("begin")
        .finish()
        .expect("finish second");
    assert!(second.fence() > first.fence());
    fx.poll().expect("poll");
    second
        .wait_timeout(&fx, Duration::from_secs(30))
        .expect("wait second");
    // Waiting on the later fence implies the earlier one completed.
    assert!(first.is_complete(&fx));
    assert!(second.is_complete(&fx));
    assert!(fx.is_complete(first.fence()));
    let pixels = second.read_pixels(&fx).expect("readback");
    assert!(pixels.iter().all(|p| *p == [0.0, 0.0, 0.0, 0.0]));

    // Synchronous path still works and returns a completed frame.
    let waited = fx
        .begin(linear_desc([64, 64]))
        .expect("begin")
        .finish_and_wait(Duration::from_secs(30))
        .expect("finish_and_wait");
    assert!(waited.is_complete(&fx));
    waited.wait(&fx).expect("wait completed");
}

#[test]
fn zero_size_is_error() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    assert!(fx.begin(FrameDesc::new([0, 64])).is_err());
}

#[test]
fn nv12_bt709_matches_reference() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    // 4x4 NV12, BT.709 limited red: Y=63, Cb=102, Cr=240.
    let video = PlanarVideoFrame::new(&device, VideoFormat::Nv12, 4, 4).expect("video");
    video
        .upload(
            &queue,
            &[&[63u8; 16], &[102, 240, 102, 240, 102, 240, 102, 240]],
        )
        .expect("upload");
    let mut frame = fx.begin(linear_desc([4, 4])).expect("begin");
    frame
        .layer(
            LayerSource::Video(&video),
            ColorMeta::bt709_limited(),
            Transform::identity(),
            Blend::Normal,
            1.0,
        )
        .expect("layer");
    let out = frame.finish().expect("finish");
    let pixels = out.read_pixels(&fx).expect("readback");
    let expected = reference::yuv_to_working(
        [63.0 / 255.0, 102.0 / 255.0, 240.0 / 255.0],
        ColorMeta::bt709_limited(),
        8,
        WorkingSpace::Linear709,
    );
    for px in &pixels {
        assert_close(*px, expected, 2e-3);
        assert!((px[3] - 1.0).abs() < 2e-3);
    }
}

#[test]
fn nv12_chroma_siting_changes_upsampling() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    // 8x4 NV12: neutral luma, chroma Cb ramp 64,96,128,160 across
    // the 4 chroma columns (Cr neutral), constant vertically.
    let video = PlanarVideoFrame::new(&device, VideoFormat::Nv12, 8, 4).expect("video");
    let mut uv = Vec::new();
    for _ in 0..2 {
        for cb in [64u8, 96, 128, 160] {
            uv.extend_from_slice(&[cb, 128]);
        }
    }
    video.upload(&queue, &[&[128u8; 32], &uv]).expect("upload");
    let cb_plane = [64.0f32, 96.0, 128.0, 160.0, 64.0, 96.0, 128.0, 160.0].map(|v| v / 255.0);
    for siting in [ChromaSiting::Left, ChromaSiting::Center] {
        let meta = ColorMeta::bt709_limited().with_chroma_siting(siting);
        let mut frame = fx.begin(linear_desc([8, 4])).expect("begin");
        frame
            .layer(
                LayerSource::Video(&video),
                meta,
                Transform::identity(),
                Blend::Normal,
                1.0,
            )
            .expect("layer");
        let out = frame.finish().expect("finish");
        let pixels = out.read_pixels(&fx).expect("readback");
        for (i, px) in pixels.iter().enumerate() {
            #[expect(clippy::cast_precision_loss)]
            let pos = [(i % 8) as f32 + 0.5, (i / 8) as f32 + 0.5];
            let cb = reference::sample_bilinear_plane(
                &cb_plane,
                [4, 2],
                reference::chroma_sample_pos(pos, siting),
            );
            let expected = reference::yuv_to_working(
                [128.0 / 255.0, cb, 128.0 / 255.0],
                meta,
                8,
                WorkingSpace::Linear709,
            );
            assert_close(*px, expected, 5e-3);
        }
    }
}

#[test]
fn hdr_metadata_reaches_output_frame() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    let hdr = HdrMetadata::new()
        .with_mastering(MasteringDisplay::bt2020_d65(4000.0, 0.0001))
        .with_max_cll(1000.0)
        .with_max_fall(250.0);
    let desc = FrameDesc::new([4, 4])
        .with_output(Output::HdrPq)
        .with_hdr(hdr);
    let out = fx.begin(desc).expect("begin").finish().expect("finish");
    assert_eq!(out.hdr(), Some(hdr));
    assert_eq!(out.meta().hdr, Some(hdr));
    assert_eq!(out.meta().primaries, ephekta::Primaries::Bt2020);
    // Without with_hdr the metadata stays absent, not zeroed.
    let plain = fx
        .begin(FrameDesc::new([4, 4]).with_output(Output::HdrPq))
        .expect("begin")
        .finish()
        .expect("finish");
    assert_eq!(plain.hdr(), None);
}

#[test]
fn p010_bt2020_pq_matches_reference() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    // P010 gray at PQ code for ~1000 nits: Y10=723 (limited), chroma neutral 512.
    // Stored as 16-bit LE with the 10-bit code in the top bits.
    let y16 = (723u16 << 6).to_le_bytes();
    let c16 = (512u16 << 6).to_le_bytes();
    let y_plane: Vec<u8> = y16.iter().copied().cycle().take(4 * 4 * 2).collect();
    let uv_plane: Vec<u8> = [c16, c16].concat().repeat(4);
    let video = PlanarVideoFrame::new(&device, VideoFormat::P010, 4, 4).expect("video");
    video
        .upload(&queue, &[&y_plane, &uv_plane])
        .expect("upload");
    let mut frame = fx.begin(linear_desc([4, 4])).expect("begin");
    frame
        .layer(
            LayerSource::Video(&video),
            ColorMeta::bt2020_pq_limited(),
            Transform::identity(),
            Blend::Normal,
            1.0,
        )
        .expect("layer");
    let out = frame.finish().expect("finish");
    let pixels = out.read_pixels(&fx).expect("readback");
    let expected = reference::yuv_to_working(
        [723.0 / 1023.0, 512.0 / 1023.0, 512.0 / 1023.0],
        ColorMeta::bt2020_pq_limited(),
        10,
        WorkingSpace::Linear709,
    );
    for px in &pixels {
        assert_close(*px, expected, 5e-3);
    }
}

#[test]
fn srgb_output_with_aces_matches_reference() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    // NV12 white through ACES + sRGB encode.
    let video = PlanarVideoFrame::new(&device, VideoFormat::Nv12, 4, 4).expect("video");
    video
        .upload(&queue, &[&[235u8; 16], &[128u8; 8]])
        .expect("upload");
    let mut frame = fx.begin(FrameDesc::new([4, 4])).expect("begin");
    frame
        .layer(
            LayerSource::Video(&video),
            ColorMeta::bt709_limited(),
            Transform::identity(),
            Blend::Normal,
            1.0,
        )
        .expect("layer");
    let out = frame.finish().expect("finish");
    assert_eq!(out.meta(), ColorMeta::srgb_full());
    let pixels = out.read_pixels(&fx).expect("readback");
    let expected = reference::encode(
        [1.0, 1.0, 1.0],
        WorkingSpace::Linear709,
        Output::SdrSrgb,
        ToneMap::Aces,
    );
    for px in &pixels {
        assert_close(*px, expected, 5e-3);
    }
}

#[test]
fn bt709_and_limited_outputs_match_reference() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    let linear = [0.18, 0.5, 0.01];
    let texture = solid_texture(&device, &queue, [linear[0], linear[1], linear[2], 1.0]);
    for (output, meta) in [
        (Output::SdrBt709, ColorMeta::bt709_rgb_full()),
        (Output::SdrSrgbLimited, ColorMeta::srgb_limited()),
        (Output::SdrBt709Limited, ColorMeta::bt709_rgb_limited()),
    ] {
        let desc = FrameDesc::new([4, 4])
            .with_output(output)
            .with_tone_map(ToneMap::None);
        let mut frame = fx.begin(desc).expect("begin");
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
        assert_eq!(out.meta(), meta, "{output:?}");
        let pixels = out.read_pixels(&fx).expect("readback");
        let expected = reference::encode(linear, WorkingSpace::Linear709, output, ToneMap::None);
        for px in &pixels {
            assert_close(*px, expected, 5e-3);
            assert!((px[3] - 1.0).abs() < 5e-3, "alpha stays full: {px:?}");
            if matches!(output, Output::SdrSrgbLimited | Output::SdrBt709Limited) {
                assert!(
                    px[..3]
                        .iter()
                        .all(|c| (16.0 / 255.0 - 5e-3..=235.0 / 255.0 + 5e-3).contains(c)),
                    "{output:?} outside limited band: {px:?}"
                );
            }
        }
    }
}

#[cfg(unix)]
#[test]
fn import_rejects_bogus_dma_buf_gracefully() {
    use ephekta::DmaBufPlane;
    let Some((device, _queue)) = gpu() else {
        return;
    };
    // /dev/null is not a dma-buf: import must error, never panic or copy.
    let file = std::fs::File::open("/dev/null").expect("dev null");
    let handle = ExternalHandle::DmaBuf {
        fds: vec![file.into()],
        modifier: 0,
        planes: vec![
            DmaBufPlane {
                fd_index: 0,
                offset: 0,
                row_pitch: 4,
            },
            DmaBufPlane {
                fd_index: 0,
                offset: 16,
                row_pitch: 4,
            },
        ],
    };
    let result = ImportedFrame::new(
        &device,
        VideoFormat::Nv12,
        [4, 4],
        ColorMeta::bt709_limited(),
        &handle,
        None,
    );
    assert!(result.is_err(), "bogus dma-buf must not import");
}

#[test]
fn sdf_circle_and_oit_order_independence() {
    use ephekta::{Instance, Shape};
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    let render = |fx: &Ephekta, instances: &[Instance]| {
        let mut frame = fx.begin(linear_desc([64, 64])).expect("begin");
        frame.instances(instances, None).expect("instances");
        let out = frame.finish().expect("finish");
        out.read_pixels(fx).expect("readback")
    };
    // Opaque red ellipse: center red, corner transparent.
    let pixels = render(
        &fx,
        &[Instance::shape(
            Shape::Ellipse,
            [32.0, 32.0],
            [16.0, 16.0],
            [1.0, 0.0, 0.0, 1.0],
        )],
    );
    let center = pixels[32 * 64 + 32];
    assert!(center[0] > 0.9 && center[3] > 0.9, "{center:?}");
    assert_eq!(pixels[0], [0.0, 0.0, 0.0, 0.0]);
    // Overlapping translucent shapes: order must not matter (OIT).
    let a = Instance::shape(
        Shape::RoundedRect,
        [28.0, 32.0],
        [16.0, 16.0],
        [1.0, 0.0, 0.0, 0.5],
    );
    let b = Instance::shape(
        Shape::RoundedRect,
        [36.0, 32.0],
        [16.0, 16.0],
        [0.0, 0.0, 1.0, 0.5],
    );
    let forward = render(&fx, &[a, b]);
    let reverse = render(&fx, &[b, a]);
    for (x, y) in forward.iter().zip(&reverse) {
        for i in 0..4 {
            assert!((x[i] - y[i]).abs() < 2e-3, "{x:?} vs {y:?}");
        }
    }
    let overlap = forward[32 * 64 + 32];
    assert!(overlap[0] > 0.2 && overlap[2] > 0.2, "{overlap:?}");
}

#[test]
fn hundred_thousand_instances() {
    use ephekta::{Instance, Shape};
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    #[expect(clippy::cast_precision_loss)]
    let instances: Vec<Instance> = (0..100_000u32)
        .map(|i| {
            Instance::shape(
                Shape::Ellipse,
                [(i % 320) as f32 * 2.0, (i / 320) as f32 * 2.0],
                [1.0, 1.0],
                [0.5, 0.5, 0.5, 0.5],
            )
        })
        .collect();
    let start = std::time::Instant::now();
    let mut frame = fx.begin(linear_desc([640, 640])).expect("begin");
    frame.instances(&instances, None).expect("instances");
    let out = frame.finish().expect("finish");
    eprintln!("100k instances record+finish: {:?}", start.elapsed());
    let pixels = out.read_pixels(&fx).expect("readback");
    assert!(pixels.iter().any(|p| p[3] > 0.0));
}

#[test]
fn layer_placement_actual_size_crop_anchor() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    // 4x4 NV12 white.
    let video = PlanarVideoFrame::new(&device, VideoFormat::Nv12, 4, 4).expect("video");
    video
        .upload(&queue, &[&[235u8; 16], &[128u8; 8]])
        .expect("upload");
    let render = |fx: &Ephekta, transform: Transform| {
        let mut frame = fx.begin(linear_desc([8, 8])).expect("begin");
        frame
            .layer(
                LayerSource::Video(&video),
                ColorMeta::bt709_limited(),
                transform,
                Blend::Normal,
                1.0,
            )
            .expect("layer");
        let out = frame.finish().expect("finish");
        out.read_pixels(fx).expect("readback")
    };
    // Identity: actual 4x4 size at the origin, not stretched to 8x8.
    let pixels = render(&fx, Transform::identity());
    assert!(pixels[3 * 8 + 3][3] > 0.9, "{:?}", pixels[3 * 8 + 3]);
    assert_eq!(pixels[4 * 8 + 4], [0.0, 0.0, 0.0, 0.0]);
    assert_eq!(pixels[7 * 8 + 7], [0.0, 0.0, 0.0, 0.0]);
    // Center 2x2 crop at 2x scale, anchor at crop center on (4, 4):
    // covers frame x/y in 2..6.
    let placed = Transform::identity()
        .with_translate([4.0, 4.0])
        .with_scale([2.0, 2.0])
        .with_anchor([1.0, 1.0])
        .with_crop(CropRect::new([1.0, 1.0], [2.0, 2.0]));
    let pixels = render(&fx, placed);
    assert!(pixels[2 * 8 + 2][3] > 0.9, "{:?}", pixels[2 * 8 + 2]);
    assert!(pixels[5 * 8 + 5][3] > 0.9, "{:?}", pixels[5 * 8 + 5]);
    assert_eq!(pixels[8 + 1], [0.0, 0.0, 0.0, 0.0]);
    assert_eq!(pixels[6 * 8 + 6], [0.0, 0.0, 0.0, 0.0]);
    // Crop outside the source is rejected at record time.
    let mut frame = fx.begin(linear_desc([8, 8])).expect("begin");
    assert!(
        frame
            .layer(
                LayerSource::Video(&video),
                ColorMeta::bt709_limited(),
                Transform::identity().with_crop(CropRect::new([3.0, 0.0], [2.0, 2.0])),
                Blend::Normal,
                1.0,
            )
            .is_err()
    );
}

#[test]
fn layer_negative_scale_flips() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    // 4x4 RGBA float: left half red, right half blue.
    let texture = device
        .create_texture(&TextureDesc {
            label: Some("ephekta-test-flip"),
            width: 4,
            height: 4,
            format: TextureFormat::Rgba32Float,
            kind: TextureKind::DirectInterpolated,
            flags: TextureFlags::COPY_SRC,
            mip_levels: 1,
        })
        .expect("texture");
    let mut raw = Vec::new();
    for _ in 0..4 {
        for x in 0..4 {
            let px: [f32; 4] = if x < 2 {
                [1.0, 0.0, 0.0, 1.0]
            } else {
                [0.0, 0.0, 1.0, 1.0]
            };
            for v in px {
                raw.extend_from_slice(&v.to_le_bytes());
            }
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
                width: 4,
                height: 4,
            },
        )
        .expect("upload");
    let mut frame = fx.begin(linear_desc([4, 4])).expect("begin");
    frame
        .layer(
            LayerSource::Rgba(&texture),
            ColorMeta::linear709(),
            Transform::identity()
                .with_translate([4.0, 0.0])
                .with_scale([-1.0, 1.0]),
            Blend::Normal,
            1.0,
        )
        .expect("layer");
    let out = frame.finish().expect("finish");
    let pixels = out.read_pixels(&fx).expect("readback");
    assert!(pixels[0][2] > 0.9 && pixels[0][0] < 0.1, "{:?}", pixels[0]);
    assert!(pixels[3][0] > 0.9 && pixels[3][2] < 0.1, "{:?}", pixels[3]);
}

fn try_target_texture(
    device: &Device,
    size: [u32; 2],
    format: TextureFormat,
    kind: TextureKind,
    mip_levels: u32,
) -> Result<Texture, NgpuError> {
    device.create_texture(&TextureDesc {
        label: Some("ephekta-test-output-target"),
        width: size[0],
        height: size[1],
        format,
        kind,
        flags: TextureFlags::COPY_SRC,
        mip_levels,
    })
}

fn target_texture(
    device: &Device,
    size: [u32; 2],
    format: TextureFormat,
    kind: TextureKind,
    mip_levels: u32,
) -> Texture {
    try_target_texture(device, size, format, kind, mip_levels).expect("target texture")
}

#[test]
fn finish_to_writes_caller_target() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    // NV12 BT.709 limited red, linear output into an 8-bit target.
    let video = PlanarVideoFrame::new(&device, VideoFormat::Nv12, 4, 4).expect("video");
    video
        .upload(
            &queue,
            &[&[63u8; 16], &[102, 240, 102, 240, 102, 240, 102, 240]],
        )
        .expect("upload");
    let target = target_texture(
        &device,
        [4, 4],
        TextureFormat::Rgba8Unorm,
        TextureKind::DirectInterpolated,
        1,
    );
    let mut frame = fx.begin(linear_desc([4, 4])).expect("begin");
    frame
        .layer(
            LayerSource::Video(&video),
            ColorMeta::bt709_limited(),
            Transform::identity(),
            Blend::Normal,
            1.0,
        )
        .expect("layer");
    // Async like finish(): no wait before the next frame reads the
    // target back as a layer; same-queue ordering covers it.
    let finished = frame.finish_to(&target).expect("finish_to");
    assert_eq!(finished.meta(), ColorMeta::linear709());
    let mut frame = fx.begin(linear_desc([4, 4])).expect("begin");
    frame
        .layer(
            LayerSource::Rgba(&target),
            finished.meta(),
            Transform::identity(),
            Blend::Normal,
            1.0,
        )
        .expect("layer");
    let out = frame.finish().expect("finish");
    assert!(out.fence() > finished.fence());
    finished
        .wait_timeout(&fx, Duration::from_secs(30))
        .expect("wait finish_to");
    assert!(finished.is_complete(&fx));
    assert!(fx.is_complete(finished.fence()));
    let pixels = out.read_pixels(&fx).expect("readback");
    let expected = reference::yuv_to_working(
        [63.0 / 255.0, 102.0 / 255.0, 240.0 / 255.0],
        ColorMeta::bt709_limited(),
        8,
        WorkingSpace::Linear709,
    );
    for px in &pixels {
        // 8-bit target quantization on top of the usual tolerance.
        assert_close(*px, expected, 0.01);
        assert!((px[3] - 1.0).abs() < 0.01);
    }
}

#[test]
fn finish_to_rejects_invalid_targets() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    let cases = [
        // Size mismatch.
        target_texture(
            &device,
            [8, 4],
            TextureFormat::Rgba16Float,
            TextureKind::DirectInterpolated,
            1,
        ),
        // Single channel.
        target_texture(
            &device,
            [4, 4],
            TextureFormat::R8Unorm,
            TextureKind::DirectInterpolated,
            1,
        ),
        // Sampled-only kind has no storage-write view.
        target_texture(
            &device,
            [4, 4],
            TextureFormat::Rgba16Float,
            TextureKind::Interpolated,
            1,
        ),
        // Only level 0 would be written.
        target_texture(
            &device,
            [4, 4],
            TextureFormat::Rgba16Float,
            TextureKind::DirectInterpolated,
            2,
        ),
    ];
    for target in &cases {
        let frame = fx.begin(linear_desc([4, 4])).expect("begin");
        assert!(
            matches!(frame.finish_to(target), Err(Error::InvalidOutputTarget(_))),
            "format {:?} kind {:?} {}x{} mips {}",
            target.format(),
            target.kind(),
            target.width(),
            target.height(),
            target.mip_levels()
        );
    }
    // sRGB would double-encode, so it must be rejected somewhere.
    // A storage-writable sRGB texture has no legal typed UAV on
    // DX12, so ngpu may reject it at creation instead of letting
    // finish_to reject it; either rejection satisfies this case.
    // The accepted target below runs afterwards, proving the
    // rejection did not remove the device.
    match try_target_texture(
        &device,
        [4, 4],
        TextureFormat::Rgba8UnormSrgb,
        TextureKind::DirectInterpolated,
        1,
    ) {
        Err(e) => eprintln!("sRGB target rejected at creation: {e}"),
        Ok(target) => {
            let frame = fx.begin(linear_desc([4, 4])).expect("begin");
            assert!(
                matches!(frame.finish_to(&target), Err(Error::InvalidOutputTarget(_))),
                "sRGB target must be rejected by finish_to if creation succeeds"
            );
        }
    }
    // A Direct (write-only) target is accepted, and the synchronous
    // variant returns a completed frame.
    let target = target_texture(
        &device,
        [4, 4],
        TextureFormat::Rgba16Float,
        TextureKind::Direct,
        1,
    );
    let frame = fx.begin(FrameDesc::new([4, 4])).expect("begin");
    let finished = frame
        .finish_to_and_wait(&target, Duration::from_secs(30))
        .expect("finish_to_and_wait");
    assert_eq!(finished.meta(), ColorMeta::srgb_full());
    assert!(finished.is_complete(&fx));
    finished.wait(&fx).expect("wait completed");
}

fn solid_texture(device: &Device, queue: &Queue, px: [f32; 4]) -> Texture {
    let texture = device
        .create_texture(&TextureDesc {
            label: Some("ephekta-test-solid"),
            width: 4,
            height: 4,
            format: TextureFormat::Rgba32Float,
            kind: TextureKind::DirectInterpolated,
            flags: TextureFlags::COPY_SRC,
            mip_levels: 1,
        })
        .expect("texture");
    let mut raw = Vec::new();
    for _ in 0..16 {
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
                width: 4,
                height: 4,
            },
        )
        .expect("upload");
    texture
}

#[test]
fn effect_between_layers_applies_in_recording_order() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    let red = solid_texture(&device, &queue, [1.0, 0.0, 0.0, 1.0]);
    let green = solid_texture(&device, &queue, [0.0, 1.0, 0.0, 1.0]);
    let mut frame = fx.begin(linear_desc([4, 4])).expect("begin");
    frame
        .layer(
            LayerSource::Rgba(&red),
            ColorMeta::linear709(),
            Transform::identity(),
            Blend::Normal,
            1.0,
        )
        .expect("red layer");
    // Per-layer effect: black out everything below, then composite
    // green over it. Under the old fixed order (all layers, then
    // effects) the result would be black.
    frame
        .effect(ephekta::Effect::Grade {
            lift: [0.0; 3],
            gamma: [1.0; 3],
            gain: [0.0; 3],
            saturation: 1.0,
        })
        .expect("grade");
    frame
        .layer(
            LayerSource::Rgba(&green),
            ColorMeta::linear709(),
            Transform::identity(),
            Blend::Normal,
            1.0,
        )
        .expect("green layer");
    assert_eq!(frame.layer_count(), 2);
    let out = frame.finish().expect("finish");
    let pixels = out.read_pixels(&fx).expect("readback");
    for px in &pixels {
        assert_close(*px, [0.0, 1.0, 0.0], 2e-3);
    }
}

#[test]
fn operations_after_upscale_run_at_target_size() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    let red = solid_texture(&device, &queue, [1.0, 0.0, 0.0, 1.0]);
    let mut frame = fx.begin(linear_desc([4, 4])).expect("begin");
    frame
        .layer(
            LayerSource::Rgba(&red),
            ColorMeta::linear709(),
            Transform::identity(),
            Blend::Normal,
            1.0,
        )
        .expect("layer");
    frame
        .upscale(ephekta::UpscaleOptions::new([8, 8]))
        .expect("upscale");
    // Second upscale is still rejected, as before.
    assert!(frame.upscale(ephekta::UpscaleOptions::new([8, 8])).is_err());
    frame
        .effect(ephekta::Effect::Grade {
            lift: [0.0, 0.5, 0.0],
            gamma: [1.0; 3],
            gain: [1.0; 3],
            saturation: 1.0,
        })
        .expect("grade after upscale");
    let out = frame.finish().expect("finish");
    assert_eq!(out.size(), [8, 8]);
    let pixels = out.read_pixels(&fx).expect("readback");
    assert_eq!(pixels.len(), 64);
    for px in &pixels {
        assert!(px[0] > 0.9 && px[1] > 0.4, "{px:?}");
    }
}

/// Ray-query shadows, auto-enabled whenever the adapter reports
/// `RAY_QUERY`. This lives in `tests/gpu.rs` (not `tests/lighting.rs`)
/// so every CI GPU job runs it: WARP via the Windows test job and
/// lavapipe via the gpu job, both with `EPHEKTA_REQUIRE_GPU=1`. Under
/// that flag a missing `RAY_QUERY` feature is a failure, not a skip,
/// so CI cannot silently stop covering this path; locally it skips
/// with the reason printed. The Apple Paravirtual device skips in
/// `gpu()` before this point.
#[test]
fn ray_query_shadow() {
    let Some((device, queue)) = gpu() else { return };
    if !device
        .runtime()
        .capabilities()
        .features
        .contains(RuntimeFeatures::RAY_QUERY)
    {
        assert!(
            std::env::var_os("EPHEKTA_REQUIRE_GPU").is_none(),
            "adapter lacks RAY_QUERY but EPHEKTA_REQUIRE_GPU is set"
        );
        eprintln!("skip: adapter does not report RAY_QUERY");
        return;
    }
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    let floor = LitQuad::new([32.0, 32.0, 10.0], [30.0, 30.0], [1.0; 3]);
    let blocker = LitQuad::new([32.0, 32.0, 0.0], [10.0, 10.0], [0.0; 3]);
    let sun = Light::Directional {
        direction: [0.0, 0.0, 1.0],
        color: [1.0; 3],
        intensity: 1.0,
        radius: 0.0,
    };
    let options = LightingOptions::new()
        .with_shadow_mode(ShadowMode::RayQuery)
        .with_shadow_samples(1)
        .with_denoise_iterations(0)
        .with_temporal_alpha(1.0);
    let mut frame = fx.begin(linear_desc([64, 64])).expect("begin");
    frame
        .lighting(&[floor, blocker], &[sun], options)
        .expect("ray-query lighting");
    let out = frame.finish().expect("finish");
    let px = out.read_pixels(&fx).expect("readback");
    assert!(px.iter().all(|p| p.iter().all(|v| v.is_finite())));
    assert!(px[8 * 64 + 8][0] > 0.5, "lit floor {:?}", px[8 * 64 + 8]);
    assert!(px[32 * 64 + 32][0] < 0.2, "blocker {:?}", px[32 * 64 + 32]);
}

/// A handle that must never reach a native import call: every test
/// using it is rejected by descriptor validation first.
fn unusable_handle() -> ExternalHandle {
    #[cfg(unix)]
    {
        ExternalHandle::DmaBuf {
            fds: Vec::new(),
            modifier: 0,
            planes: Vec::new(),
        }
    }
    #[cfg(not(unix))]
    {
        ExternalHandle::Win32Shared(ephekta::NativeHandle::new(1).expect("nonzero"))
    }
}

#[test]
fn imported_texture_zero_size_is_error() {
    let Some((device, _queue)) = gpu() else {
        return;
    };
    let result = ImportedTexture::new(
        &device,
        [0, 4],
        TextureFormat::Rgba8Unorm,
        ColorMeta::srgb_full(),
        &unusable_handle(),
        None,
    );
    assert!(result.is_err(), "zero-size import must not succeed");
}

#[test]
fn imported_frame_odd_extent_is_error() {
    let Some((device, _queue)) = gpu() else {
        return;
    };
    let result = ImportedFrame::new(
        &device,
        VideoFormat::Nv12,
        [5, 4],
        ColorMeta::bt709_limited(),
        &unusable_handle(),
        None,
    );
    assert!(result.is_err(), "odd-extent import must not succeed");
}

#[cfg(unix)]
#[test]
fn import_rejects_mismatched_dma_buf_layout() {
    use ephekta::DmaBufPlane;
    let Some((device, _queue)) = gpu() else {
        return;
    };
    let file = std::fs::File::open("/dev/null").expect("dev null");
    // NV12 needs two planes; one plane is a layout mismatch.
    let one_plane = ExternalHandle::DmaBuf {
        fds: vec![file.try_clone().expect("clone").into()],
        modifier: 0,
        planes: vec![DmaBufPlane {
            fd_index: 0,
            offset: 0,
            row_pitch: 4,
        }],
    };
    let result = ImportedFrame::new(
        &device,
        VideoFormat::Nv12,
        [4, 4],
        ColorMeta::bt709_limited(),
        &one_plane,
        None,
    );
    assert!(result.is_err(), "one-plane NV12 must not import");
    // fd_index past the fd list.
    let bad_index = ExternalHandle::DmaBuf {
        fds: vec![file.into()],
        modifier: 0,
        planes: vec![
            DmaBufPlane {
                fd_index: 7,
                offset: 0,
                row_pitch: 4,
            },
            DmaBufPlane {
                fd_index: 7,
                offset: 16,
                row_pitch: 4,
            },
        ],
    };
    let result = ImportedFrame::new(
        &device,
        VideoFormat::Nv12,
        [4, 4],
        ColorMeta::bt709_limited(),
        &bad_index,
        None,
    );
    assert!(result.is_err(), "out-of-range fd_index must not import");
}

#[cfg(unix)]
#[test]
fn imported_texture_rejects_bogus_dma_buf() {
    use ephekta::DmaBufPlane;
    let Some((device, _queue)) = gpu() else {
        return;
    };
    let file = std::fs::File::open("/dev/null").expect("dev null");
    let handle = ExternalHandle::DmaBuf {
        fds: vec![file.into()],
        modifier: 0,
        planes: vec![DmaBufPlane {
            fd_index: 0,
            offset: 0,
            row_pitch: 16,
        }],
    };
    let result = ImportedTexture::new(
        &device,
        [4, 4],
        TextureFormat::Rgba8Unorm,
        ColorMeta::srgb_full(),
        &handle,
        None,
    );
    assert!(result.is_err(), "bogus dma-buf texture must not import");
}

/// Upload an `Rgba32Float` texture from row-major pixels.
fn pattern_texture(device: &Device, queue: &Queue, size: [u32; 2], pixels: &[[f32; 4]]) -> Texture {
    assert_eq!(pixels.len(), (size[0] * size[1]) as usize);
    let texture = device
        .create_texture(&TextureDesc {
            label: Some("ephekta-test-pattern"),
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
    let Some((device, queue)) = gpu() else { return };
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
}

#[test]
#[expect(clippy::cast_precision_loss)]
fn rotated_layer_matches_reference() {
    let Some((device, queue)) = gpu() else { return };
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
            let pos =
                reference::layer_source_pos([x as f32 + 0.5, y as f32 + 0.5], transform, src_size)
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
}

#[test]
fn all_blend_modes_match_reference() {
    let Some((device, queue)) = gpu() else { return };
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
}

#[test]
fn crop_anchor_negative_scale_matches_reference() {
    let Some((device, queue)) = gpu() else { return };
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
}

#[test]
fn nv12_planar_output_code_values() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    // Linear red 4x4, no tone map: BT.709 limited codes Y=63,
    // Cb=102, Cr=240 (nonlinear red through the 709 matrix).
    let texture = pattern_texture(&device, &queue, [4, 4], &[[1.0, 0.0, 0.0, 1.0]; 16]);
    let mut frame = fx
        .begin(FrameDesc::new([4, 4]).with_tone_map(ToneMap::None))
        .expect("begin");
    frame
        .layer(
            LayerSource::Rgba(&texture),
            ColorMeta::linear709(),
            Transform::identity(),
            Blend::Normal,
            1.0,
        )
        .expect("layer");
    let out = frame
        .finish_planar(PlanarOutputDesc::nv12_bt709_limited())
        .expect("finish_planar");
    assert_eq!(out.format(), VideoFormat::Nv12);
    assert_eq!(out.size(), [4, 4]);
    assert_eq!(out.meta(), ColorMeta::bt709_limited());
    let planes = out.read_planes(&fx).expect("read_planes");
    assert_eq!(planes.len(), 2);
    assert!(
        planes[0].iter().all(|y| y.abs_diff(63) <= 1),
        "{:?}",
        planes[0]
    );
    assert!(
        planes[1]
            .as_chunks::<2>()
            .0
            .iter()
            .all(|uv| uv[0].abs_diff(102) <= 1 && uv[1].abs_diff(240) <= 1),
        "{:?}",
        planes[1]
    );
}

#[test]
fn planar_roundtrip_preserves_codes() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    // NV12 gradient luma, constant chroma: in through composite,
    // back out through planar encode with the same metadata. The
    // codes stay inside the RGB gamut (Y 64..=190, Cb/Cr 110/145):
    // out-of-gamut codes cannot round-trip, because the working
    // space clamps negative components before re-encode.
    let y_plane: Vec<u8> = (0..64u8).map(|i| 64 + i * 2).collect();
    let video = PlanarVideoFrame::new(&device, VideoFormat::Nv12, 8, 8).expect("video");
    video
        .upload(&queue, &[&y_plane, &[110u8, 145].repeat(16)])
        .expect("upload");
    let mut frame = fx
        .begin(FrameDesc::new([8, 8]).with_tone_map(ToneMap::None))
        .expect("begin");
    frame
        .layer(
            LayerSource::Video(&video),
            ColorMeta::bt709_limited(),
            Transform::identity(),
            Blend::Normal,
            1.0,
        )
        .expect("layer");
    let out = frame
        .finish_planar(PlanarOutputDesc::nv12_bt709_limited())
        .expect("finish_planar");
    let planes = out.read_planes(&fx).expect("read_planes");
    for (actual, expected) in planes[0].iter().zip(&y_plane) {
        assert!(actual.abs_diff(*expected) <= 2, "{actual} vs {expected}");
    }
    assert!(
        planes[1]
            .as_chunks::<2>()
            .0
            .iter()
            .all(|uv| uv[0].abs_diff(110) <= 2 && uv[1].abs_diff(145) <= 2),
        "{:?}",
        planes[1]
    );
    // The written planes upload into a PlanarVideoFrame and
    // composite back to the same image (encoder-input shape).
    let again = PlanarVideoFrame::new(&device, VideoFormat::Nv12, 8, 8).expect("video");
    again
        .upload(&queue, &[&planes[0], &planes[1]])
        .expect("re-upload");
    let mut frame = fx.begin(linear_desc([8, 8])).expect("begin");
    frame
        .layer(
            LayerSource::Video(&again),
            out.meta(),
            Transform::identity(),
            Blend::Normal,
            1.0,
        )
        .expect("layer");
    let pixels = frame
        .finish()
        .expect("finish")
        .read_pixels(&fx)
        .expect("readback");
    for (i, px) in pixels.iter().enumerate() {
        let expected = reference::yuv_to_working(
            [f32::from(y_plane[i]) / 255.0, 110.0 / 255.0, 145.0 / 255.0],
            ColorMeta::bt709_limited(),
            8,
            WorkingSpace::Linear709,
        );
        assert_close(*px, expected, 5e-3);
    }
}

#[test]
fn p010_planar_output_10bit_codes() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    // Linear white in a 2020 working space, PQ: Y10 limited code
    // for 1000 nits is 723, chroma neutral 512.
    let texture = pattern_texture(&device, &queue, [4, 4], &[[1.0, 1.0, 1.0, 1.0]; 16]);
    let mut frame = fx
        .begin(
            FrameDesc::new([4, 4])
                .with_working(WorkingSpace::Linear2020)
                .with_tone_map(ToneMap::None),
        )
        .expect("begin");
    frame
        .layer(
            LayerSource::Rgba(&texture),
            ColorMeta::linear709().with_primaries(ephekta::Primaries::Bt2020),
            Transform::identity(),
            Blend::Normal,
            1.0,
        )
        .expect("layer");
    let out = frame
        .finish_planar(PlanarOutputDesc::p010_bt2020_pq_limited())
        .expect("finish_planar");
    assert_eq!(out.meta(), ColorMeta::bt2020_pq_limited());
    let planes = out.read_planes(&fx).expect("read_planes");
    let code10 = |bytes: &[u8]| -> Vec<u16> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b) >> 6)
            .collect()
    };
    assert!(
        code10(&planes[0]).iter().all(|y| y.abs_diff(723) <= 2),
        "{:?}",
        code10(&planes[0])
    );
    assert!(
        code10(&planes[1]).iter().all(|c| c.abs_diff(512) <= 2),
        "{:?}",
        code10(&planes[1])
    );
}

#[test]
fn yuv420p_planar_output_matches_reference_and_siting() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    // 4x4 linear pattern, full-range BT.709 YUV420P. Expected codes
    // from the CPU reference, including siting downsample.
    let mut pixels = Vec::new();
    for y in 0..4 {
        for x in 0..4 {
            #[expect(clippy::cast_precision_loss)]
            pixels.push([x as f32 / 3.0, y as f32 / 3.0, 0.25, 1.0]);
        }
    }
    let texture = pattern_texture(&device, &queue, [4, 4], &pixels);
    let mut chroma_by_siting = Vec::new();
    for siting in [ChromaSiting::Left, ChromaSiting::Center] {
        let meta = ColorMeta::bt709_limited()
            .with_range(Range::Full)
            .with_chroma_siting(siting);
        let mut frame = fx
            .begin(FrameDesc::new([4, 4]).with_tone_map(ToneMap::None))
            .expect("begin");
        frame
            .layer(
                LayerSource::Rgba(&texture),
                ColorMeta::linear709(),
                Transform::identity(),
                Blend::Normal,
                1.0,
            )
            .expect("layer");
        let out = frame
            .finish_planar(PlanarOutputDesc::new(VideoFormat::Yuv420p, meta))
            .expect("finish_planar");
        let planes = out.read_planes(&fx).expect("read_planes");
        assert_eq!(planes.len(), 3);
        let ycbcr: Vec<[f32; 3]> = pixels
            .iter()
            .map(|px| {
                reference::working_to_ycbcr(
                    [px[0], px[1], px[2]],
                    WorkingSpace::Linear709,
                    meta,
                    8,
                    ToneMap::None,
                )
            })
            .collect();
        for (actual, expected) in planes[0].iter().zip(&ycbcr) {
            #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let code = (expected[0] * 255.0).round() as u8;
            assert!(actual.abs_diff(code) <= 2, "{actual} vs {code}");
        }
        for block_y in 0..2u32 {
            for block_x in 0..2u32 {
                let expected =
                    reference::downsample_chroma(&ycbcr, [4, 4], [block_x, block_y], siting);
                let index = (block_y * 2 + block_x) as usize;
                for (channel, plane) in [(0usize, &planes[1]), (1, &planes[2])] {
                    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let code = (expected[channel] * 255.0).round() as u8;
                    assert!(
                        plane[index].abs_diff(code) <= 2,
                        "{siting:?} block {block_x},{block_y} ch{channel}: {} vs {code}",
                        plane[index]
                    );
                }
            }
        }
        chroma_by_siting.push(planes[1].clone());
    }
    // Siting changes the downsampled chroma on a gradient.
    assert_ne!(chroma_by_siting[0], chroma_by_siting[1]);
}

#[test]
fn planar_output_rejects_unsuitable_targets() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    // Odd finished size.
    let frame = fx.begin(FrameDesc::new([5, 4])).expect("begin");
    assert!(matches!(
        frame.finish_planar(PlanarOutputDesc::nv12_bt709_limited()),
        Err(Error::InvalidOutputTarget(_))
    ));
    // Identity matrix / linear transfer metadata.
    for meta in [
        ColorMeta::srgb_full(),
        ColorMeta::bt709_limited().with_transfer(ephekta::Transfer::Linear),
    ] {
        let frame = fx.begin(FrameDesc::new([4, 4])).expect("begin");
        assert!(matches!(
            frame.finish_planar(PlanarOutputDesc::new(VideoFormat::Nv12, meta)),
            Err(Error::InvalidOutputTarget(_))
        ));
    }
    // Caller planes: wrong count, sampled-only kind, wrong format.
    let y = target_texture(
        &device,
        [4, 4],
        TextureFormat::R8Unorm,
        TextureKind::DirectInterpolated,
        1,
    );
    let frame = fx.begin(FrameDesc::new([4, 4])).expect("begin");
    assert!(matches!(
        frame.finish_to_planar(
            PlanarOutputDesc::nv12_bt709_limited(),
            std::slice::from_ref(&y)
        ),
        Err(Error::InvalidOutputTarget(_))
    ));
    let uv_sampled = target_texture(
        &device,
        [2, 2],
        TextureFormat::Rg8Unorm,
        TextureKind::Interpolated,
        1,
    );
    let frame = fx.begin(FrameDesc::new([4, 4])).expect("begin");
    assert!(matches!(
        frame.finish_to_planar(
            PlanarOutputDesc::nv12_bt709_limited(),
            &[y.clone(), uv_sampled]
        ),
        Err(Error::InvalidOutputTarget(_))
    ));
    // Correct caller planes are written (empty frame: limited black).
    let uv = target_texture(
        &device,
        [2, 2],
        TextureFormat::Rg8Unorm,
        TextureKind::DirectInterpolated,
        1,
    );
    let frame = fx
        .begin(FrameDesc::new([4, 4]).with_tone_map(ToneMap::None))
        .expect("begin");
    let finished = frame
        .finish_to_planar_and_wait(
            PlanarOutputDesc::nv12_bt709_limited(),
            &[y, uv],
            Duration::from_secs(30),
        )
        .expect("finish_to_planar");
    assert_eq!(finished.meta(), ColorMeta::bt709_limited());
    assert!(finished.is_complete(&fx));
}

#[test]
fn small_offset_and_offscreen_layers_composite_exactly() {
    let Some((device, queue)) = gpu() else { return };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    // 4x4 solid red source (solid_texture is 4x4).
    let red = solid_texture(&device, &queue, [1.0, 0.0, 0.0, 1.0]);
    let green = solid_texture(&device, &queue, [0.0, 1.0, 0.0, 1.0]);
    let mut frame = fx.begin(linear_desc([64, 48])).expect("begin");
    // Small layer at an offset: the composite dispatch is clamped
    // to its AABB, but the covered pixels must be exactly the
    // layer rectangle and everything else transparent.
    frame
        .layer(
            LayerSource::Rgba(&red),
            ColorMeta::linear709(),
            Transform::identity().with_translate([40.0, 30.0]),
            Blend::Normal,
            1.0,
        )
        .expect("offset layer");
    // Fully off-frame layer: no dispatch, no pixels.
    frame
        .layer(
            LayerSource::Rgba(&green),
            ColorMeta::linear709(),
            Transform::identity().with_translate([1000.0, 1000.0]),
            Blend::Normal,
            1.0,
        )
        .expect("offscreen layer");
    // Partially off-frame layer at the corner.
    frame
        .layer(
            LayerSource::Rgba(&green),
            ColorMeta::linear709(),
            Transform::identity().with_translate([-2.0, -2.0]),
            Blend::Normal,
            1.0,
        )
        .expect("partial layer");
    let pixels = frame
        .finish()
        .expect("finish")
        .read_pixels(&fx)
        .expect("readback");
    assert_eq!(pixels.len(), 64 * 48);
    for (i, px) in pixels.iter().enumerate() {
        let (x, y) = (i % 64, i / 64);
        let expected = if (40..44).contains(&x) && (30..34).contains(&y) {
            [1.0, 0.0, 0.0]
        } else if x < 2 && y < 2 {
            [0.0, 1.0, 0.0]
        } else {
            [0.0, 0.0, 0.0]
        };
        assert_close(*px, expected, 2e-3);
    }
}
