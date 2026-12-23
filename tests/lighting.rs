//! Phase 5 lighting GPU tests. Skipped without an adapter;
//! CI sets `EPHEKTA_REQUIRE_GPU=1`. Ray-query path is opt-in via
//! `EPHEKTA_RT=1` (ngpu DX12 ray-query AV is undiagnosed).

use ephekta::ngpu::api::{Device, Instance, Queue, RequestAdapterOptions, RuntimeDescriptor};
use ephekta::{
    Ephekta, FrameDesc, Light, LightingOptions, LitQuad, Output, ShadowMode, ToneMap, WorkingSpace,
};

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

fn desc() -> FrameDesc {
    FrameDesc {
        size: [64, 64],
        working: WorkingSpace::Linear709,
        output: Output::Linear,
        tone_map: ToneMap::None,
    }
}

fn render(
    fx: &mut Ephekta,
    quads: &[LitQuad],
    lights: &[Light],
    options: LightingOptions,
) -> Vec<[f32; 4]> {
    let mut frame = fx.begin(desc()).expect("begin");
    frame.lighting(quads, lights, options).expect("lighting");
    let out = frame.finish().expect("finish");
    out.read_pixels(fx).expect("readback")
}

fn sun() -> Light {
    Light::Directional {
        direction: [0.0, 0.0, 1.0],
        color: [1.0; 3],
        intensity: 1.0,
        radius: 0.0,
    }
}

#[test]
fn lit_quad_is_brighter_than_background() {
    let Some((device, queue)) = gpu() else { return };
    let mut fx = Ephekta::new(&device, &queue).expect("ephekta");
    let quads = [LitQuad::new([32.0, 32.0, 10.0], [20.0, 20.0], [1.0; 3])];
    let px = render(&mut fx, &quads, &[sun()], LightingOptions::default());
    let center = px[32 * 64 + 32];
    let corner = px[0];
    assert!(center[0] > 0.5, "center {center:?}");
    assert!(corner[0].abs() < 1e-4, "corner {corner:?}");
    assert!(px.iter().all(|p| p.iter().all(|v| v.is_finite())));
}

#[test]
fn occluder_casts_shadow() {
    let Some((device, queue)) = gpu() else { return };
    let mut fx = Ephekta::new(&device, &queue).expect("ephekta");
    let floor = LitQuad::new([32.0, 32.0, 10.0], [30.0, 30.0], [1.0; 3]);
    let blocker = LitQuad::new([32.0, 32.0, 0.0], [10.0, 10.0], [0.0; 3]);
    let options = LightingOptions {
        shadow_samples: 1,
        denoise_iterations: 0,
        temporal_alpha: 1.0,
        ..LightingOptions::default()
    };
    // Beside the blocker the floor is lit; the blocker itself is black.
    let px = render(&mut fx, &[floor, blocker], &[sun()], options);
    assert!(px[8 * 64 + 8][0] > 0.5, "lit floor {:?}", px[8 * 64 + 8]);
    assert!(px[32 * 64 + 32][0] < 0.2, "blocker {:?}", px[32 * 64 + 32]);
}

#[test]
fn temporal_accumulation_is_stable() {
    let Some((device, queue)) = gpu() else { return };
    let mut fx = Ephekta::new(&device, &queue).expect("ephekta");
    let quads = [LitQuad::new([32.0, 32.0, 10.0], [20.0, 20.0], [0.8; 3])];
    let first = render(&mut fx, &quads, &[sun()], LightingOptions::default());
    let second = render(&mut fx, &quads, &[sun()], LightingOptions::default());
    let a = first[32 * 64 + 32][0];
    let b = second[32 * 64 + 32][0];
    assert!((a - b).abs() < 0.05, "temporal drift {a} -> {b}");
}

#[test]
fn ray_query_opt_in() {
    if std::env::var_os("EPHEKTA_RT").is_none() {
        return;
    }
    let Some((device, queue)) = gpu() else { return };
    let mut fx = Ephekta::new(&device, &queue).expect("ephekta");
    let quads = [LitQuad::new([32.0, 32.0, 10.0], [20.0, 20.0], [1.0; 3])];
    let options = LightingOptions {
        shadow_mode: ShadowMode::RayQuery,
        ..LightingOptions::default()
    };
    let px = render(&mut fx, &quads, &[sun()], options);
    assert!(px[32 * 64 + 32][0] > 0.5);
}

#[test]
fn invalid_lighting_is_error() {
    let Some((device, queue)) = gpu() else { return };
    let mut fx = Ephekta::new(&device, &queue).expect("ephekta");
    let mut frame = fx.begin(desc()).expect("begin");
    let mut quad = LitQuad::new([0.0; 3], [1.0; 2], [1.0; 3]);
    quad.ior = 0.5;
    assert!(
        frame
            .lighting(&[quad], &[], LightingOptions::default())
            .is_err()
    );
}
