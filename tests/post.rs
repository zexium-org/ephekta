//! Phase 4 post effect GPU tests. Skipped without an adapter;
//! CI sets `EPHEKTA_REQUIRE_GPU=1`.

use ephekta::ngpu::api::{Device, Instance, Queue, RequestAdapterOptions, RuntimeDescriptor};
use ephekta::{Effect, Ephekta, FrameDesc, Output, ToneMap, WorkingSpace};

fn gpu() -> Option<(Device, Queue)> {
    let require = std::env::var_os("EPHEKTA_REQUIRE_GPU").is_some();
    let attempt = (|| {
        let instance = Instance::new()?;
        let adapter = instance.request_adapter(&RequestAdapterOptions::default())?;
        let runtime = adapter.request_runtime(&RuntimeDescriptor::default())?;
        Device::new(runtime)
    })();
    match attempt {
        Ok(pair) => Some(pair),
        Err(e) => {
            assert!(!require, "no GPU: {e}");
            None
        }
    }
}

fn desc(size: [u32; 2]) -> FrameDesc {
    FrameDesc {
        size,
        working: WorkingSpace::Linear709,
        output: Output::Linear,
        tone_map: ToneMap::None,
    }
}

/// Render an empty (black) frame with one effect; also used as a smoke
/// test that every effect encodes and submits.
fn render(effect: Effect) -> Option<Vec<[f32; 4]>> {
    let (device, queue) = gpu()?;
    let mut fx = Ephekta::new(&device, &queue).expect("ephekta");
    let mut frame = fx.begin(desc([64, 64])).expect("begin");
    frame.effect(effect).expect("effect");
    let out = frame.finish().expect("finish");
    Some(out.read_pixels(&fx).expect("readback"))
}

#[test]
fn identity_grade_and_lut_keep_black() {
    let Some(px) = render(Effect::Grade {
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
    let Some(px) = render(Effect::Lut3d { size: 2, data }) else {
        return;
    };
    assert!(px.iter().all(|p| p[0].abs() < 1e-4));
}

#[test]
fn lift_brightens_black() {
    let Some(px) = render(Effect::Grade {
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
    let effects = [
        Effect::Bloom {
            threshold: 0.5,
            knee: 0.5,
            strength: 1.0,
            levels: 4,
        },
        Effect::GaussianBlur { sigma: 2.0 },
        Effect::RadialBlur {
            center: [0.5, 0.5],
            strength: 0.5,
            samples: 8,
        },
        Effect::DirectionalBlur {
            angle: 0.5,
            length: 8.0,
            samples: 8,
        },
        Effect::ChromaticAberration { amount: 4.0 },
        Effect::Curves {
            rgb: [[0.0, 0.0, 1.0, 0.0]; 3],
        },
        Effect::Hsl {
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
    let Some((device, queue)) = gpu() else { return };
    let mut fx = Ephekta::new(&device, &queue).expect("ephekta");
    let mut frame = fx.begin(desc([8, 8])).expect("begin");
    assert!(frame.effect(Effect::GaussianBlur { sigma: -1.0 }).is_err());
}
