use super::*;

fn render_video<'d>(
    fx: &Ephekta<'d>,
    video: &PlanarVideoFrame<'d, 2>,
    transform: Transform,
) -> Vec<[f32; 4]> {
    let mut frame = fx.begin(linear_desc([8, 8])).expect("begin");
    frame
        .layer(
            LayerSource::Video2(video),
            ColorMeta::bt709_limited(),
            transform,
            Blend::Normal,
            1.0,
        )
        .expect("layer");
    let out = frame.finish().expect("finish");
    out.read_pixels(fx).expect("readback")
}

#[cfg(unix)]
#[test]
fn import_rejects_bogus_dma_buf_gracefully() {
    use ephekta::DmaBufPlane;
    let _ = with_gpu(|device, _queue| {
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
    });
}

#[test]
fn sdf_circle_and_oit_order_independence() {
    use ephekta::{Instance, Shape};
    let _ = with_gpu(|device, queue| {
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
    });
}

#[test]
fn hundred_thousand_instances() {
    use ephekta::{Instance, Shape};
    let _ = with_gpu(|device, queue| {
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
    });
}

#[test]
fn layer_placement_actual_size_crop_anchor() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        // 4x4 NV12 white.
        let video = PlanarVideoFrame::new_nv12(&device, 4, 4).expect("video");
        video
            .upload_sync(&queue, &[&[235u8; 16], &[128u8; 8]])
            .expect("upload");
        let render = |transform| render_video(&fx, &video, transform);
        // Identity: actual 4x4 size at the origin, not stretched to 8x8.
        let pixels = render(Transform::identity());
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
        let pixels = render(placed);
        assert!(pixels[2 * 8 + 2][3] > 0.9, "{:?}", pixels[2 * 8 + 2]);
        assert!(pixels[5 * 8 + 5][3] > 0.9, "{:?}", pixels[5 * 8 + 5]);
        assert_eq!(pixels[8 + 1], [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(pixels[6 * 8 + 6], [0.0, 0.0, 0.0, 0.0]);
        // Crop outside the source is rejected at record time.
        let mut frame = fx.begin(linear_desc([8, 8])).expect("begin");
        assert!(
            frame
                .layer(
                    LayerSource::Video2(&video),
                    ColorMeta::bt709_limited(),
                    Transform::identity().with_crop(CropRect::new([3.0, 0.0], [2.0, 2.0])),
                    Blend::Normal,
                    1.0,
                )
                .is_err()
        );
    });
}

#[test]
fn layer_negative_scale_flips() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        // 4x4 RGBA float: left half red, right half blue.
        let texture = create_texture(
            &device,
            Some("ephekta-test-flip"),
            [4, 4],
            TextureFormat::Rgba32Float,
            TextureKind::DirectInterpolated,
            TextureFlags::COPY_SRC,
            1,
        )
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
            .write_texture_sync(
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
    });
}

#[test]
fn finish_to_writes_caller_target() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        // NV12 BT.709 limited red, linear output into an 8-bit target.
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
                LayerSource::Video2(&video),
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
    });
}

#[test]
fn finish_to_rejects_invalid_targets() {
    let _ = with_gpu(|device, queue| {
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
    });
}
