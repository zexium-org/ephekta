//! Phase 4 post effect GPU tests. Skipped without an adapter and
//! on the Apple Paravirtual device (see `tests/common`); CI sets
//! `EPHEKTA_REQUIRE_GPU=1`.

mod common;

use common::with_gpu;
#[path = "common/texture.rs"]
mod common_texture;
use common_texture::{Texture, create_texture};
use ephekta::ngpu::api::device::{Device, Queue};
use ephekta::ngpu::api::resource::{TextureDataLayout, TextureFlags, TextureFormat, TextureKind};
use ephekta::{Effect, Ephekta, FrameDesc, Output, Plane, ToneMap};

fn desc(size: [u32; 2]) -> FrameDesc {
    FrameDesc::new(size)
        .with_output(Output::Linear)
        .with_tone_map(ToneMap::None)
}

fn black<'d>(device: &Device<'d>, queue: &Queue<'d>) -> Texture<'d> {
    let texture = create_texture(
        device,
        Some("black"),
        [64, 64],
        TextureFormat::Rgba8Unorm,
        TextureKind::DirectInterpolated,
        TextureFlags::COPY_DST,
        1,
    )
    .expect("texture");
    let data: Vec<u8> = [0, 0, 0, 255].repeat(64 * 64);
    let layout = TextureDataLayout {
        mip_level: 0,
        x: 0,
        y: 0,
        width: 64,
        height: 64,
    };
    queue
        .write_texture_sync(&texture, &data, &layout)
        .expect("upload");
    texture
}

/// Render an opaque black frame with one effect; also used as a smoke
/// test that every effect encodes and submits.
fn render<F: for<'d> FnOnce(&Device<'d>) -> Effect<'d>>(make_effect: F) -> Option<Vec<[f32; 4]>> {
    with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        let mut frame = fx.begin(desc([64, 64])).expect("begin");
        // Color operations skip clear pixels, so start from opaque black.
        let black = black(&device, &queue);
        frame
            .planes(&[Plane::new(black, 0.0)], None)
            .expect("planes");
        frame.effect(make_effect(&device)).expect("effect");
        let out = frame.finish().expect("finish");
        out.read_pixels(&fx).expect("readback")
    })
}

#[test]
fn identity_grade_and_lut_keep_black() {
    let Some(px) = render(|_| Effect::Grade {
        lift: [0.0; 3],
        gamma: [1.0; 3],
        gain: [1.0; 3],
        saturation: 1.0,
    }) else {
        return;
    };
    assert!(px.iter().all(|p| p[0].abs() < 1e-4));
    let mut data = Vec::new();
    for z in 0u8..2 {
        for y in 0u8..2 {
            for x in 0u8..2 {
                data.push([f32::from(x), f32::from(y), f32::from(z)]);
            }
        }
    }
    let Some(px) = render(|_| Effect::Lut3d { size: 2, data }) else {
        return;
    };
    assert!(px.iter().all(|p| p[0].abs() < 1e-4));
}

#[test]
fn lift_brightens_black() {
    let Some(px) = render(|_| Effect::Grade {
        lift: [0.25; 3],
        gamma: [1.0; 3],
        gain: [1.0; 3],
        saturation: 1.0,
    }) else {
        return;
    };
    assert!(px.iter().all(|p| (p[0] - 0.25).abs() < 1e-3), "{:?}", px[0]);
}

#[test]
fn all_effects_encode() {
    let effects: [for<'d> fn(&Device<'d>) -> Effect<'d>; 7] = [
        |_| Effect::Bloom {
            threshold: 0.5,
            knee: 0.5,
            strength: 1.0,
            levels: 4,
        },
        |_| Effect::GaussianBlur { sigma: 2.0 },
        |_| Effect::RadialBlur {
            center: [0.5, 0.5],
            strength: 0.5,
            samples: 8,
        },
        |_| Effect::DirectionalBlur {
            angle: 0.5,
            length: 8.0,
            samples: 8,
        },
        |_| Effect::ChromaticAberration { amount: 4.0 },
        |_| Effect::Curves {
            rgb: [[0.0, 0.0, 1.0, 0.0]; 3],
        },
        |_| Effect::Hsl {
            hue_shift: 30.0,
            saturation: 1.2,
            lightness: 0.0,
            hue_center: 0.0,
            hue_width: 360.0,
        },
    ];
    for effect in effects {
        let Some(px) = render(effect) else { return };
        assert_eq!(px.len(), 64 * 64);
        assert!(px.iter().all(|p| p.iter().all(|v| v.is_finite())));
    }
}

#[test]
fn invalid_effect_is_error() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        let mut frame = fx.begin(desc([8, 8])).expect("begin");
        assert!(frame.effect(Effect::GaussianBlur { sigma: -1.0 }).is_err());
    });
}
