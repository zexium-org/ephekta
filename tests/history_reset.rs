//! `Ephekta::reset_history` GPU tests: a scene cut must not ghost
//! the previous scene through TAA or SVGF temporal accumulation.
//! Skipped without an adapter; CI sets `EPHEKTA_REQUIRE_GPU=1`.

use ephekta::ngpu::api::{Device, Queue};
mod common;

use ephekta::{
    Blend, ColorMeta, Ephekta, FrameDesc, LayerSource, Light, LightingOptions, LitQuad, Output,
    PlanarVideoFrame, TaaOptions, ToneMap, Transform, VideoFormat, WorkingSpace,
};

fn desc() -> FrameDesc {
    FrameDesc {
        size: [64, 64],
        working: WorkingSpace::Linear709,
        output: Output::Linear,
        tone_map: ToneMap::None,
    }
}

/// NV12 frame, left half `left` luma and right half `right` luma,
/// neutral chroma.
fn halves(device: &Device, queue: &Queue, left: u8, right: u8) -> PlanarVideoFrame {
    let video = PlanarVideoFrame::new(device, VideoFormat::Nv12, 64, 64).expect("video");
    let mut y = Vec::with_capacity(64 * 64);
    for _ in 0..64 {
        y.extend_from_slice(&[left; 32]);
        y.extend_from_slice(&[right; 32]);
    }
    video
        .upload(queue, &[&y, &[128u8; 64 * 32]])
        .expect("upload");
    video
}

fn render_taa(fx: &mut Ephekta, video: &PlanarVideoFrame) -> Vec<[f32; 4]> {
    let mut frame = fx.begin(desc()).expect("begin");
    frame
        .layer(
            LayerSource::Video(video),
            ColorMeta::bt709_limited(),
            Transform::identity(),
            Blend::Normal,
            1.0,
        )
        .expect("layer");
    frame
        .taa(TaaOptions {
            current_weight: 0.15,
        })
        .expect("taa");
    let out = frame.finish().expect("finish");
    out.read_pixels(fx).expect("readback")
}

#[test]
fn reset_history_stops_taa_ghosting() {
    let Some((device, queue)) = common::gpu() else {
        return;
    };
    let mut fx = Ephekta::new(&device, &queue).expect("ephekta");
    // Resetting with no history yet is a no-op, and idempotent.
    fx.reset_history();
    fx.reset_history();

    let white_left = halves(&device, &queue, 235, 16);
    let black_left = halves(&device, &queue, 16, 235);
    // Pixel just left of the boundary: its 3x3 neighborhood spans
    // both halves, so history survives the neighborhood clamp and
    // ghosting is observable here (uniform areas clamp it away).
    let boundary = 32 * 64 + 31;

    let first = render_taa(&mut fx, &white_left);
    assert!(first[boundary][0] > 0.9, "first {first:?}");
    // Scene cut without reset: the white history ghosts into the
    // now-black left half.
    let ghosted = render_taa(&mut fx, &black_left);
    assert!(
        ghosted[boundary][0] > 0.5,
        "expected TAA ghost, got {:?}",
        ghosted[boundary]
    );
    // Same cut after reset: no history, the pixel is the current
    // frame's black.
    fx.reset_history();
    let cut = render_taa(&mut fx, &black_left);
    assert!(
        cut[boundary][0] < 0.1,
        "expected no ghost after reset, got {:?}",
        cut[boundary]
    );
}

fn render_lit(fx: &mut Ephekta, albedo: [f32; 3]) -> Vec<[f32; 4]> {
    let quads = [LitQuad::new([32.0, 32.0, 10.0], [30.0, 30.0], albedo)];
    let lights = [Light::Directional {
        direction: [0.0, 0.0, 1.0],
        color: [1.0; 3],
        intensity: 1.0,
        radius: 0.0,
    }];
    let options = LightingOptions {
        shadow_samples: 1,
        ambient: [0.0; 3],
        environment: [0.0; 3],
        denoise_iterations: 0,
        temporal_alpha: 0.2,
        gi_strength: 0.0,
        ..LightingOptions::default()
    };
    let mut frame = fx.begin(desc()).expect("begin");
    frame.lighting(&quads, &lights, options).expect("lighting");
    let out = frame.finish().expect("finish");
    out.read_pixels(fx).expect("readback")
}

#[test]
fn reset_history_stops_svgf_ghosting() {
    let Some((device, queue)) = common::gpu() else {
        return;
    };
    let mut fx = Ephekta::new(&device, &queue).expect("ephekta");
    let center = 32 * 64 + 32;

    let bright = render_lit(&mut fx, [1.0; 3]);
    assert!(bright[center][0] > 0.5, "bright {:?}", bright[center]);
    // Same geometry, black albedo: SVGF accumulation (alpha 0.2)
    // keeps most of the bright history.
    let ghosted = render_lit(&mut fx, [0.0; 3]);
    assert!(
        ghosted[center][0] > 0.4,
        "expected SVGF ghost, got {:?}",
        ghosted[center]
    );
    fx.reset_history();
    let cut = render_lit(&mut fx, [0.0; 3]);
    assert!(
        cut[center][0] < 0.05,
        "expected no ghost after reset, got {:?}",
        cut[center]
    );
}
