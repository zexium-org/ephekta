use super::*;

#[test]
fn nv12_planar_output_code_values() {
    let _ = with_gpu(|device, queue| {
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
    });
}

#[test]
fn planar_roundtrip_preserves_codes() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        // NV12 gradient luma, constant chroma: in through composite,
        // back out through planar encode with the same metadata. The
        // codes stay inside the RGB gamut (Y 64..=190, Cb/Cr 110/145):
        // out-of-gamut codes cannot round-trip, because the working
        // space clamps negative components before re-encode.
        let y_plane: Vec<u8> = (0..64u8).map(|i| 64 + i * 2).collect();
        let video = PlanarVideoFrame::new_nv12(&device, 8, 8).expect("video");
        video
            .upload_sync(&queue, &[&y_plane, &[110u8, 145].repeat(16)])
            .expect("upload");
        let mut frame = fx
            .begin(FrameDesc::new([8, 8]).with_tone_map(ToneMap::None))
            .expect("begin");
        frame
            .layer(
                LayerSource::Video2(&video),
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
        let again = PlanarVideoFrame::new_nv12(&device, 8, 8).expect("video");
        again
            .upload_sync(&queue, &[&planes[0], &planes[1]])
            .expect("re-upload");
        let mut frame = fx.begin(linear_desc([8, 8])).expect("begin");
        frame
            .layer(
                LayerSource::Video2(&again),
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
    });
}

#[test]
fn p010_planar_output_10bit_codes() {
    let _ = with_gpu(|device, queue| {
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
    });
}

#[test]
fn yuv420p_planar_output_matches_reference_and_siting() {
    let _ = with_gpu(|device, queue| {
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
    });
}

#[test]
fn planar_output_rejects_unsuitable_targets() {
    let _ = with_gpu(|device, queue| {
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
    });
}

#[test]
fn small_offset_and_offscreen_layers_composite_exactly() {
    let _ = with_gpu(|device, queue| {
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
    });
}
