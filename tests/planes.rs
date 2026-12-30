//! Ray-traced plane pass GPU tests. Skipped like the other GPU tests.

mod common;

use common::gpu;
use ephekta::ngpu::api::{
    Device, Queue, Texture, TextureDataLayout, TextureDesc, TextureFlags, TextureFormat,
    TextureKind,
};
use ephekta::{Effect, Ephekta, FrameDesc, Light, Output, Plane, PlaneLighting, ToneMap};

const SIZE: u16 = 64;

/// A frame-sized image that is `color` inside `columns` and clear elsewhere.
fn image(device: &Device, queue: &Queue, color: [u8; 4], columns: std::ops::Range<u16>) -> Texture {
    let texture = device
        .create_texture(&TextureDesc {
            label: Some("plane"),
            width: u32::from(SIZE),
            height: u32::from(SIZE),
            format: TextureFormat::Rgba8Unorm,
            kind: TextureKind::DirectInterpolated,
            flags: TextureFlags::COPY_DST,
            mip_levels: 1,
        })
        .expect("texture");
    let data: Vec<u8> = (0..SIZE)
        .flat_map(|_| 0..SIZE)
        .flat_map(|x| if columns.contains(&x) { color } else { [0; 4] })
        .collect();
    queue
        .write_texture(
            &texture,
            &data,
            &TextureDataLayout {
                mip_level: 0,
                x: 0,
                y: 0,
                width: u32::from(SIZE),
                height: u32::from(SIZE),
            },
        )
        .expect("upload");
    texture
}

fn render(
    fx: &Ephekta,
    planes: &[Plane],
    lighting: Option<PlaneLighting>,
    effect: Option<Effect>,
) -> Vec<[f32; 4]> {
    let mut frame = fx
        .begin(
            FrameDesc::new([u32::from(SIZE); 2])
                .with_output(Output::Linear)
                .with_tone_map(ToneMap::None),
        )
        .expect("begin");
    frame.planes(planes, lighting).expect("planes");
    if let Some(effect) = effect {
        frame.effect(effect).expect("effect");
    }
    let out = frame.finish().expect("finish");
    out.read_pixels(fx).expect("readback")
}

fn at(pixels: &[[f32; 4]], x: usize, y: usize) -> [f32; 4] {
    pixels
        .get(y * usize::from(SIZE) + x)
        .copied()
        .unwrap_or_default()
}

#[test]
fn nearer_planes_cover_and_shadow_farther_ones() {
    let Some((device, queue)) = gpu() else {
        return;
    };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    let floor = Plane::new(image(&device, &queue, [255; 4], 0..SIZE), 100.0);
    let wall = Plane::new(image(&device, &queue, [255, 0, 0, 255], 20..30), 50.0);

    let flat = render(&fx, &[wall.clone(), floor.clone()], None, None);
    assert!(at(&flat, 25, 32)[1] < 0.01, "{:?}", at(&flat, 25, 32));
    assert!(at(&flat, 45, 32)[1] > 0.99);

    // Light travels toward +x and +z, so the shadow falls to the right.
    let lighting = PlaneLighting {
        lights: vec![Light::Directional {
            direction: [0.3, 0.0, 1.0],
            color: [1.0; 3],
            intensity: 1.0,
            radius: 0.0,
        }],
        ambient: [0.0; 3],
        shadow_samples: 1,
        emissive_samples: 1,
    };
    let lit = render(&fx, &[floor, wall], Some(lighting), None);
    assert!(at(&lit, 40, 32)[1] < 0.05, "shadow {:?}", at(&lit, 40, 32));
    assert!(at(&lit, 55, 32)[1] > 0.8, "lit {:?}", at(&lit, 55, 32));
}

#[test]
fn color_effects_leave_clear_pixels_clear() {
    let Some((device, queue)) = gpu() else {
        return;
    };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    let plane = Plane::new(image(&device, &queue, [128, 128, 128, 255], 0..32), 10.0);
    let lift = Effect::Grade {
        lift: [0.25; 3],
        gamma: [1.0; 3],
        gain: [1.0; 3],
        saturation: 1.0,
    };
    let pixels = render(&fx, &[plane], None, Some(lift));
    assert!(at(&pixels, 10, 10)[0] > 0.6);
    assert!(at(&pixels, 50, 10).iter().all(|v| v.abs() < 1e-3));
}

/// Each pixel column belongs to one plane, so neighbouring invocations
/// read different images.
#[test]
fn many_planes_each_read_their_own_image() {
    let Some((device, queue)) = gpu() else {
        return;
    };
    let fx = Ephekta::new(&device, &queue).expect("ephekta");
    let shade = |x: u16| u8::try_from(x * 4 + 3).unwrap_or(u8::MAX);
    let planes: Vec<Plane> = (0..SIZE)
        .map(|x| {
            let color = [shade(x), 0, 0, 255];
            Plane::new(image(&device, &queue, color, x..x + 1), 10.0)
        })
        .collect();
    let pixels = render(&fx, &planes, None, None);
    for x in 0..SIZE {
        let expected = f32::from(shade(x)) / 255.0;
        let actual = at(&pixels, usize::from(x), 5)[0];
        assert!((actual - expected).abs() < 0.01, "{x}: {actual}");
    }
}
