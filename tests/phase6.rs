//! Phase 6 GPU tests: hybrid GI, `DoF` / motion blur, TAA + upscale.
//! Skipped without an adapter and on the Apple Paravirtual device
//! (see `tests/common`); CI sets `EPHEKTA_REQUIRE_GPU=1`.

use ephekta::ngpu::api::device::{Device, Queue};
use ephekta::ngpu::api::resource::{TextureDataLayout, TextureFlags, TextureFormat, TextureKind};

mod common;

use common::with_gpu;
#[path = "common/texture.rs"]
mod common_texture;
use common_texture::{Texture, create_texture};
use ephekta::{
    Effect, Ephekta, FrameDesc, Light, LightingOptions, LitQuad, Output, TaaOptions, ToneMap,
    UpscaleOptions,
};

fn desc(size: [u32; 2]) -> FrameDesc {
    FrameDesc::new(size)
        .with_output(Output::Linear)
        .with_tone_map(ToneMap::None)
}

/// Constant `RGBA32Float` texture (depth in R, velocity in RG).
fn aux_texture<'d>(
    device: &Device<'d>,
    queue: &Queue<'d>,
    size: [u32; 2],
    value: [f32; 4],
) -> Texture<'d> {
    let texture = create_texture(
        device,
        Some("ephekta-test-aux"),
        [size[0], size[1]],
        TextureFormat::Rgba32Float,
        TextureKind::DirectInterpolated,
        TextureFlags::COPY_SRC,
        1,
    )
    .expect("aux texture");
    let mut raw = Vec::new();
    for _ in 0..size[0] * size[1] {
        for v in value {
            raw.extend_from_slice(&v.to_le_bytes());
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
                width: size[0],
                height: size[1],
            },
        )
        .expect("aux upload");
    texture
}

#[test]
fn emissive_quad_gi_lights_floor() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        let mut emitter = LitQuad::new([32.0, 32.0, 0.0], [12.0, 12.0], [0.0; 3]);
        emitter.emissive = [3.0, 1.0, 0.0];
        emitter.normal = [0.0, 0.0, 1.0]; // emits toward the floor (+z)
        let floor = LitQuad::new([32.0, 32.0, 40.0], [30.0, 30.0], [1.0; 3]);
        // No lights at all: only ambient + GI can light the floor.
        let render = |fx: &Ephekta, gi_strength: f32| {
            let options = LightingOptions::new()
                .with_ambient([0.0; 3])
                .with_environment([0.0; 3])
                .with_denoise_iterations(0)
                .with_temporal_alpha(1.0)
                .with_gi_strength(gi_strength);
            let mut frame = fx.begin(desc([64, 64])).expect("begin");
            frame
                .lighting(&[floor, emitter], &[] as &[Light], options)
                .expect("lighting");
            let out = frame.finish().expect("finish");
            out.read_pixels(fx).expect("readback")
        };
        let with_gi = render(&fx, 1.0);
        let without = render(&fx, 0.0);
        // Floor pixel just outside the emitter quad.
        let i = 32 * 64 + 52;
        assert!(
            with_gi[i][0] > without[i][0] + 0.01,
            "gi {:?} vs no-gi {:?}",
            with_gi[i],
            without[i]
        );
        assert!(with_gi.iter().all(|p| p.iter().all(|v| v.is_finite())));
    });
}

#[test]
fn dof_and_motion_blur_encode() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        let depth = aux_texture(&device, &queue, [64, 64], [10.0, 0.0, 0.0, 1.0]);
        let velocity = aux_texture(&device, &queue, [64, 64], [8.0, 0.0, 0.0, 1.0]);
        for effect in [
            Effect::DepthOfField {
                depth: depth.clone(),
                focus_depth: 10.0,
                aperture: 50.0,
                max_radius: 16.0,
                blades: 6,
            },
            Effect::DepthOfField {
                depth,
                focus_depth: 5.0,
                aperture: 50.0,
                max_radius: 16.0,
                blades: 0,
            },
            Effect::MotionBlur {
                velocity: velocity.clone(),
                shutter: 1.0,
                samples: 16,
            },
        ] {
            let mut frame = fx.begin(desc([64, 64])).expect("begin");
            frame.effect(effect).expect("effect");
            let out = frame.finish().expect("finish");
            let px = out.read_pixels(&fx).expect("readback");
            assert_eq!(px.len(), 64 * 64);
            assert!(px.iter().all(|p| p.iter().all(|v| v.is_finite())));
        }
        // Invalid parameters are errors, not panics.
        let mut frame = fx.begin(desc([8, 8])).expect("begin");
        assert!(
            frame
                .effect(Effect::MotionBlur {
                    velocity,
                    shutter: -1.0,
                    samples: 8,
                })
                .is_err()
        );
    });
}

#[test]
fn taa_history_and_upscale_size() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        for _ in 0..2 {
            let mut frame = fx.begin(desc([64, 64])).expect("begin");
            frame.taa(TaaOptions::new(0.15)).expect("taa");
            frame
                .upscale(UpscaleOptions::new([128, 96]))
                .expect("upscale");
            let out = frame.finish().expect("finish");
            assert_eq!(out.size(), [128, 96]);
            let px = out.read_pixels(&fx).expect("readback");
            assert_eq!(px.len(), 128 * 96);
            assert!(px.iter().all(|p| p.iter().all(|v| v.is_finite())));
        }
        // Double recording and out-of-range targets are errors.
        let mut frame = fx.begin(desc([64, 64])).expect("begin");
        frame.taa(TaaOptions::default()).expect("taa");
        assert!(frame.taa(TaaOptions::default()).is_err());
        assert!(frame.upscale(UpscaleOptions::new([32, 64])).is_err());
        assert!(frame.upscale(UpscaleOptions::new([512, 64])).is_err());
    });
}
