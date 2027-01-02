//! `Ephekta::reset_history` GPU tests: a scene cut must not ghost
//! the previous scene through TAA or SVGF temporal accumulation.
//! Skipped without an adapter; CI sets `EPHEKTA_REQUIRE_GPU=1`.

use ephekta::ngpu::api::device::{Device, Queue};
mod common;

use ephekta::{
    Blend, ColorMeta, Ephekta, FrameDesc, LayerSource, Light, LightingOptions, LitQuad, Output,
    PlanarVideoFrame, TaaOptions, ToneMap, Transform,
};

fn desc() -> FrameDesc {
    FrameDesc::new([64, 64])
        .with_output(Output::Linear)
        .with_tone_map(ToneMap::None)
}

/// NV12 frame, left half `left` luma and right half `right` luma,
/// neutral chroma.
fn halves<'d>(
    device: &Device<'d>,
    queue: &Queue<'d>,
    left: u8,
    right: u8,
) -> PlanarVideoFrame<'d, 2> {
    let video = PlanarVideoFrame::new_nv12(device, 64, 64).expect("video");
    let mut y = Vec::with_capacity(64 * 64);
    for _ in 0..64 {
        y.extend_from_slice(&[left; 32]);
        y.extend_from_slice(&[right; 32]);
    }
    video
        .upload_sync(queue, &[&y, &[128u8; 64 * 32]])
        .expect("upload");
    video
}

fn render_taa<'d>(fx: &Ephekta<'d>, video: &PlanarVideoFrame<'d, 2>) -> Vec<[f32; 4]> {
    let mut frame = fx.begin(desc()).expect("begin");
    frame
        .layer(
            LayerSource::Video2(video),
            ColorMeta::bt709_limited(),
            Transform::identity(),
            Blend::Normal,
            1.0,
        )
        .expect("layer");
    frame.taa(TaaOptions::new(0.15)).expect("taa");
    let out = frame.finish().expect("finish");
    out.read_pixels(fx).expect("readback")
}

#[test]
fn reset_history_stops_taa_ghosting() {
    let _ = common::with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        // Resetting with no history yet is a no-op, and idempotent.
        fx.reset_history();
        fx.reset_history();

        let white_left = halves(&device, &queue, 235, 16);
        let black_left = halves(&device, &queue, 16, 235);
        // Pixel just left of the boundary: its 3x3 neighborhood spans
        // both halves, so history survives the neighborhood clamp and
        // ghosting is observable here (uniform areas clamp it away).
        let boundary = 32 * 64 + 31;

        let first = render_taa(&fx, &white_left);
        assert!(first[boundary][0] > 0.9, "first {first:?}");
        // Scene cut without reset: the white history ghosts into the
        // now-black left half.
        let ghosted = render_taa(&fx, &black_left);
        assert!(
            ghosted[boundary][0] > 0.5,
            "expected TAA ghost, got {:?}",
            ghosted[boundary]
        );
        // Same cut after reset: no history, the pixel is the current
        // frame's black.
        fx.reset_history();
        let cut = render_taa(&fx, &black_left);
        assert!(
            cut[boundary][0] < 0.1,
            "expected no ghost after reset, got {:?}",
            cut[boundary]
        );
    });
}

fn render_lit(fx: &Ephekta, albedo: [f32; 3]) -> Vec<[f32; 4]> {
    let quads = [LitQuad::new([32.0, 32.0, 10.0], [30.0, 30.0], albedo)];
    let lights = [Light::Directional {
        direction: [0.0, 0.0, 1.0],
        color: [1.0; 3],
        intensity: 1.0,
        radius: 0.0,
    }];
    let options = LightingOptions::new()
        .with_shadow_samples(1)
        .with_ambient([0.0; 3])
        .with_environment([0.0; 3])
        .with_denoise_iterations(0)
        .with_temporal_alpha(0.2)
        .with_gi_strength(0.0);
    let mut frame = fx.begin(desc()).expect("begin");
    frame.lighting(&quads, &lights, options).expect("lighting");
    let out = frame.finish().expect("finish");
    out.read_pixels(fx).expect("readback")
}

#[test]
fn reset_history_stops_svgf_ghosting() {
    let _ = common::with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        let center = 32 * 64 + 32;

        let bright = render_lit(&fx, [1.0; 3]);
        assert!(bright[center][0] > 0.5, "bright {:?}", bright[center]);
        // Same geometry, black albedo: SVGF accumulation (alpha 0.2)
        // keeps most of the bright history.
        let ghosted = render_lit(&fx, [0.0; 3]);
        assert!(
            ghosted[center][0] > 0.4,
            "expected SVGF ghost, got {:?}",
            ghosted[center]
        );
        fx.reset_history();
        let cut = render_lit(&fx, [0.0; 3]);
        assert!(
            cut[center][0] < 0.05,
            "expected no ghost after reset, got {:?}",
            cut[center]
        );
    });
}

#[test]
fn interleaved_recording_and_finish_order_history() {
    let _ = common::with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        let white_left = halves(&device, &queue, 235, 16);
        let black_left = halves(&device, &queue, 16, 235);
        let boundary = 32 * 64 + 31;

        // Two frames recorded alternately from one context, finished in
        // the opposite order to recording. History is consumed at
        // finish time, so the white frame (finished first) installs
        // history and the black frame (finished second) ghosts from it,
        // even though it was recorded first.
        let mut black = fx.begin(desc()).expect("begin black");
        black
            .layer(
                LayerSource::Video2(&black_left),
                ColorMeta::bt709_limited(),
                Transform::identity(),
                Blend::Normal,
                1.0,
            )
            .expect("layer black");
        let mut white = fx.begin(desc()).expect("begin white");
        white
            .layer(
                LayerSource::Video2(&white_left),
                ColorMeta::bt709_limited(),
                Transform::identity(),
                Blend::Normal,
                1.0,
            )
            .expect("layer white");
        black.taa(TaaOptions::new(0.15)).expect("taa black");
        white.taa(TaaOptions::new(0.15)).expect("taa white");

        let white_px = white
            .finish()
            .expect("finish white")
            .read_pixels(&fx)
            .expect("readback white");
        assert!(white_px[boundary][0] > 0.9, "white {white_px:?}");
        let black_px = black
            .finish()
            .expect("finish black")
            .read_pixels(&fx)
            .expect("readback black");
        assert!(
            black_px[boundary][0] > 0.5,
            "expected finish-order TAA ghost, got {:?}",
            black_px[boundary]
        );

        // reset_history between finishes discards the retained history
        // for the next finish, even if that frame was already recorded.
        let mut cut = fx.begin(desc()).expect("begin cut");
        cut.layer(
            LayerSource::Video2(&black_left),
            ColorMeta::bt709_limited(),
            Transform::identity(),
            Blend::Normal,
            1.0,
        )
        .expect("layer cut");
        cut.taa(TaaOptions::new(0.15)).expect("taa cut");
        fx.reset_history();
        let cut_px = cut
            .finish()
            .expect("finish cut")
            .read_pixels(&fx)
            .expect("readback cut");
        assert!(
            cut_px[boundary][0] < 0.1,
            "expected no ghost after reset, got {:?}",
            cut_px[boundary]
        );
    });
}

#[test]
fn layer_after_taa_does_not_mutate_retained_history() {
    let _ = common::with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        let white_left = halves(&device, &queue, 235, 16);
        let black_left = halves(&device, &queue, 16, 235);
        let black = halves(&device, &queue, 16, 16);
        let boundary = 32 * 64 + 31;

        // Frame 1: TAA retains the resolved white-left image as
        // history (shared ownership, no copy), then an opaque black
        // layer composites over it in place. Copy-on-write must keep
        // the retained history white-left.
        let mut frame = fx.begin(desc()).expect("begin");
        frame
            .layer(
                LayerSource::Video2(&white_left),
                ColorMeta::bt709_limited(),
                Transform::identity(),
                Blend::Normal,
                1.0,
            )
            .expect("layer");
        frame.taa(TaaOptions::new(0.15)).expect("taa");
        frame
            .layer(
                LayerSource::Video2(&black),
                ColorMeta::bt709_limited(),
                Transform::identity(),
                Blend::Normal,
                1.0,
            )
            .expect("cover layer");
        let covered = frame
            .finish()
            .expect("finish")
            .read_pixels(&fx)
            .expect("readback");
        assert!(
            covered[boundary][0] < 0.1,
            "covered {:?}",
            covered[boundary]
        );

        // Frame 2: black-left TAA ghosts from the retained white-left
        // history. If the cover layer had mutated the history texture,
        // there would be no ghost.
        let ghosted = render_taa(&fx, &black_left);
        assert!(
            ghosted[boundary][0] > 0.5,
            "expected TAA ghost from unmutated history, got {:?}",
            ghosted[boundary]
        );
    });
}

#[test]
fn layer_after_lighting_does_not_mutate_retained_history() {
    let _ = common::with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        let black = halves(&device, &queue, 16, 16);
        let center = 32 * 64 + 32;
        let quads = [LitQuad::new([32.0, 32.0, 10.0], [30.0, 30.0], [1.0; 3])];
        let lights = [Light::Directional {
            direction: [0.0, 0.0, 1.0],
            color: [1.0; 3],
            intensity: 1.0,
            radius: 0.0,
        }];
        let options = LightingOptions::new()
            .with_shadow_samples(1)
            .with_ambient([0.0; 3])
            .with_environment([0.0; 3])
            .with_denoise_iterations(0)
            .with_temporal_alpha(0.2)
            .with_gi_strength(0.0);

        // Bright lighting retains its denoised texture as SVGF history
        // (shared ownership, no copy); an opaque black layer over it
        // must copy-on-write instead of mutating the history.
        let mut frame = fx.begin(desc()).expect("begin");
        frame.lighting(&quads, &lights, options).expect("lighting");
        frame
            .layer(
                LayerSource::Video2(&black),
                ColorMeta::bt709_limited(),
                Transform::identity(),
                Blend::Normal,
                1.0,
            )
            .expect("cover layer");
        let covered = frame
            .finish()
            .expect("finish")
            .read_pixels(&fx)
            .expect("readback");
        assert!(covered[center][0] < 0.1, "covered {:?}", covered[center]);

        // Black albedo next frame still ghosts from the bright history.
        let ghosted = render_lit(&fx, [0.0; 3]);
        assert!(
            ghosted[center][0] > 0.4,
            "expected SVGF ghost from unmutated history, got {:?}",
            ghosted[center]
        );
    });
}
