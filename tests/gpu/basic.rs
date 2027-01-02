use super::*;

#[test]
fn empty_frame_is_transparent_black() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        let frame = fx.begin(linear_desc([64, 64])).expect("begin");
        assert_eq!(frame.layer_count(), 0);
        let out = frame.finish().expect("finish");
        assert_eq!(out.size(), [64, 64]);
        assert_eq!(out.meta(), ColorMeta::linear709());
        let pixels = out.read_pixels(&fx).expect("readback");
        assert_eq!(pixels.len(), 64 * 64);
        assert!(pixels.iter().all(|p| *p == [0.0, 0.0, 0.0, 0.0]));
    });
}

#[test]
fn pipelines_are_lazy_and_shared_between_instances() {
    let _ = with_gpu(|device, queue| {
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
    });
}

#[test]
fn finish_is_async_and_fence_orders_frames() {
    let _ = with_gpu(|device, queue| {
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
    });
}

#[test]
fn zero_size_is_error() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        assert!(fx.begin(FrameDesc::new([0, 64])).is_err());
    });
}

#[test]
fn nv12_bt709_matches_reference() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        // 4x4 NV12, BT.709 limited red: Y=63, Cb=102, Cr=240.
        let video = PlanarVideoFrame::new_nv12(&device, 4, 4).expect("video");
        video
            .upload_sync(
                &queue,
                &[
                    &[63u8; 16][..],
                    &[102, 240, 102, 240, 102, 240, 102, 240][..],
                ],
            )
            .expect("upload");
        let mut frame = fx.begin(linear_desc([4, 4])).expect("begin");
        frame
            .layer(
                LayerSource::Video2(&video),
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
    });
}

#[test]
fn nv12_chroma_siting_changes_upsampling() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        // 8x4 NV12: neutral luma, chroma Cb ramp 64,96,128,160 across
        // the 4 chroma columns (Cr neutral), constant vertically.
        let video = PlanarVideoFrame::new_nv12(&device, 8, 4).expect("video");
        let mut uv = Vec::new();
        for _ in 0..2 {
            for cb in [64u8, 96, 128, 160] {
                uv.extend_from_slice(&[cb, 128]);
            }
        }
        video
            .upload_sync(&queue, &[&[128u8; 32], &uv])
            .expect("upload");
        let cb_plane = [64.0f32, 96.0, 128.0, 160.0, 64.0, 96.0, 128.0, 160.0].map(|v| v / 255.0);
        for siting in [ChromaSiting::Left, ChromaSiting::Center] {
            let meta = ColorMeta::bt709_limited().with_chroma_siting(siting);
            let mut frame = fx.begin(linear_desc([8, 4])).expect("begin");
            frame
                .layer(
                    LayerSource::Video2(&video),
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
    });
}

#[test]
fn hdr_metadata_reaches_output_frame() {
    let _ = with_gpu(|device, queue| {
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
    });
}

#[test]
fn p010_bt2020_pq_matches_reference() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        // P010 gray at PQ code for ~1000 nits: Y10=723 (limited), chroma neutral 512.
        // Stored as 16-bit LE with the 10-bit code in the top bits.
        let y16 = (723u16 << 6).to_le_bytes();
        let c16 = (512u16 << 6).to_le_bytes();
        let y_plane: Vec<u8> = y16.iter().copied().cycle().take(4 * 4 * 2).collect();
        let uv_plane: Vec<u8> = [c16, c16].concat().repeat(4);
        let video = PlanarVideoFrame::new_p010(&device, 4, 4).expect("video");
        video
            .upload_sync(&queue, &[&y_plane, &uv_plane])
            .expect("upload");
        let mut frame = fx.begin(linear_desc([4, 4])).expect("begin");
        frame
            .layer(
                LayerSource::Video2(&video),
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
    });
}

#[test]
fn srgb_output_with_aces_matches_reference() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        // NV12 white through ACES + sRGB encode.
        let video = PlanarVideoFrame::new_nv12(&device, 4, 4).expect("video");
        video
            .upload_sync(&queue, &[&[235u8; 16], &[128u8; 8]])
            .expect("upload");
        let mut frame = fx.begin(FrameDesc::new([4, 4])).expect("begin");
        frame
            .layer(
                LayerSource::Video2(&video),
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
    });
}

#[test]
fn bt709_and_limited_outputs_match_reference() {
    let _ = with_gpu(|device, queue| {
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
            let expected =
                reference::encode(linear, WorkingSpace::Linear709, output, ToneMap::None);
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
    });
}
