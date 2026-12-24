//! GPU pixel tests against the CPU reference (`ephekta::reference`).
//! Skipped without an adapter; CI sets `EPHEKTA_REQUIRE_GPU=1`.

use ephekta::ngpu::api::{
    Device, Instance, Queue, RequestAdapterOptions, RuntimeDescriptor, Texture, TextureDesc,
    TextureFlags, TextureFormat, TextureKind,
};
use ephekta::reference;
use ephekta::{
    Blend, ColorMeta, Ephekta, Error, FrameDesc, LayerSource, Output, PlanarVideoFrame, ToneMap,
    Transform, VideoFormat, WorkingSpace,
};

fn gpu() -> Option<(Device, Queue)> {
    let require = std::env::var_os("EPHEKTA_REQUIRE_GPU").is_some();
    let attempt = (|| {
        let instance = Instance::new()?;
        let adapter = instance.request_adapter(&RequestAdapterOptions::default())?;
        eprintln!("adapter: {:?}", adapter.get_info());
        let runtime = adapter.request_runtime(&RuntimeDescriptor::default())?;
        Device::new(runtime)
    })();
    match attempt {
        Ok(pair) => Some(pair),
        Err(e) => {
            assert!(!require, "no GPU: {e}");
            eprintln!("skip: no GPU: {e}");
            None
        }
    }
}

fn linear_desc(size: [u32; 2]) -> FrameDesc {
    FrameDesc {
        size,
        working: WorkingSpace::Linear709,
        output: Output::Linear,
        tone_map: ToneMap::None,
    }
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
    let mut fx = Ephekta::new(&device, &queue).expect("ephekta");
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
fn zero_size_is_error() {
    let Some((device, queue)) = gpu() else { return };
    let mut fx = Ephekta::new(&device, &queue).expect("ephekta");
    assert!(fx.begin(FrameDesc::new([0, 64])).is_err());
}

#[test]
fn nv12_bt709_matches_reference() {
    let Some((device, queue)) = gpu() else { return };
    let mut fx = Ephekta::new(&device, &queue).expect("ephekta");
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
fn p010_bt2020_pq_matches_reference() {
    let Some((device, queue)) = gpu() else { return };
    let mut fx = Ephekta::new(&device, &queue).expect("ephekta");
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
    let mut fx = Ephekta::new(&device, &queue).expect("ephekta");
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

#[cfg(unix)]
#[test]
fn import_rejects_bogus_dma_buf_gracefully() {
    use ephekta::{DmaBufPlane, ExternalHandle, ImportedFrame};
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
    let mut fx = Ephekta::new(&device, &queue).expect("ephekta");
    let render = |fx: &mut Ephekta, instances: &[Instance]| {
        let mut frame = fx.begin(linear_desc([64, 64])).expect("begin");
        frame.instances(instances, None).expect("instances");
        let out = frame.finish().expect("finish");
        out.read_pixels(fx).expect("readback")
    };
    // Opaque red ellipse: center red, corner transparent.
    let pixels = render(
        &mut fx,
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
    let forward = render(&mut fx, &[a, b]);
    let reverse = render(&mut fx, &[b, a]);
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
    let mut fx = Ephekta::new(&device, &queue).expect("ephekta");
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

fn target_texture(
    device: &Device,
    size: [u32; 2],
    format: TextureFormat,
    kind: TextureKind,
    mip_levels: u32,
) -> Texture {
    device
        .create_texture(&TextureDesc {
            label: Some("ephekta-test-output-target"),
            width: size[0],
            height: size[1],
            format,
            kind,
            flags: TextureFlags::COPY_SRC,
            mip_levels,
        })
        .expect("target texture")
}

#[test]
fn finish_to_writes_caller_target() {
    let Some((device, queue)) = gpu() else { return };
    let mut fx = Ephekta::new(&device, &queue).expect("ephekta");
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
    let meta = frame.finish_to(&target).expect("finish_to");
    assert_eq!(meta, ColorMeta::linear709());
    // Read the target back as the next frame's layer.
    let mut frame = fx.begin(linear_desc([4, 4])).expect("begin");
    frame
        .layer(
            LayerSource::Rgba(&target),
            meta,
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
        // 8-bit target quantization on top of the usual tolerance.
        assert_close(*px, expected, 0.01);
        assert!((px[3] - 1.0).abs() < 0.01);
    }
}

#[test]
fn finish_to_rejects_invalid_targets() {
    let Some((device, queue)) = gpu() else { return };
    let mut fx = Ephekta::new(&device, &queue).expect("ephekta");
    let cases = [
        // Size mismatch.
        target_texture(
            &device,
            [8, 4],
            TextureFormat::Rgba16Float,
            TextureKind::DirectInterpolated,
            1,
        ),
        // sRGB would double-encode.
        target_texture(
            &device,
            [4, 4],
            TextureFormat::Rgba8UnormSrgb,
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
    // A Direct (write-only) target is accepted.
    let target = target_texture(
        &device,
        [4, 4],
        TextureFormat::Rgba16Float,
        TextureKind::Direct,
        1,
    );
    let frame = fx.begin(FrameDesc::new([4, 4])).expect("begin");
    assert_eq!(
        frame.finish_to(&target).expect("finish_to"),
        ColorMeta::srgb_full()
    );
}
