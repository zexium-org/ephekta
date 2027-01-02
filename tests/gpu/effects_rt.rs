use super::*;

#[test]
fn effect_between_layers_applies_in_recording_order() {
    let _ = with_gpu(|device, queue| {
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
    });
}

#[test]
fn operations_after_upscale_run_at_target_size() {
    let _ = with_gpu(|device, queue| {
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
    });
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
    let _ = with_gpu(|device, queue| {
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
    });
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
    let _ = with_gpu(|device, _queue| {
        let result = ImportedTexture::new(
            &device,
            [0, 4],
            TextureFormat::Rgba8Unorm,
            ColorMeta::srgb_full(),
            &unusable_handle(),
            None,
        );
        assert!(result.is_err(), "zero-size import must not succeed");
    });
}

#[test]
fn imported_frame_odd_extent_is_error() {
    let _ = with_gpu(|device, _queue| {
        let result = ImportedFrame::new(
            &device,
            VideoFormat::Nv12,
            [5, 4],
            ColorMeta::bt709_limited(),
            &unusable_handle(),
            None,
        );
        assert!(result.is_err(), "odd-extent import must not succeed");
    });
}

#[cfg(unix)]
#[test]
fn import_rejects_mismatched_dma_buf_layout() {
    use ephekta::DmaBufPlane;
    let _ = with_gpu(|device, _queue| {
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
    });
}

#[cfg(unix)]
#[test]
fn imported_texture_rejects_bogus_dma_buf() {
    use ephekta::DmaBufPlane;
    let _ = with_gpu(|device, _queue| {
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
    });
}
