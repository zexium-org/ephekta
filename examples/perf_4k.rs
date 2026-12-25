//! Frame-time measurement for a 4K-class composite workload.
//!
//! Usage: `cargo run --release --example perf_4k -- [width height frames layers]`
//! Defaults: 3840x2160, 120 frames, 4 layers, plus bloom + grade + TAA.
//!
//! What is measured, and what is not:
//! - `wall ms/frame`: submit-to-completion throughput with up to 3
//!   frames in flight. This is the number that decides 60 fps.
//! - `cpu ms/frame`: time inside `Frame::finish` (encode + submit).
//! - `gpu busy ms/frame`: ngpu's accumulated GPU time, which only
//!   Metal populates today; elsewhere it prints `n/a` rather than a
//!   guessed value.
//!
//! Software adapters (lavapipe, WARP) execute on CPU: their numbers
//! say nothing about real GPU performance. The adapter is printed
//! so the numbers are never read out of context.

use std::time::{Duration, Instant};

use ephekta::ngpu::api::{
    Instance, RequestAdapterOptions, RuntimeDescriptor, TextureDataLayout, TextureDesc,
    TextureFlags, TextureFormat, TextureKind,
};
use ephekta::{
    Blend, ColorMeta, Effect, Ephekta, FrameDesc, LayerSource, Output, TaaOptions, ToneMap,
    Transform, WorkingSpace,
};

fn arg(index: usize, default: u32) -> u32 {
    std::env::args()
        .nth(index)
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

#[expect(clippy::too_many_lines)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let size = [arg(1, 3840), arg(2, 2160)];
    let frames = arg(3, 120).max(1);
    let layers = arg(4, 4).max(1);

    let instance = Instance::new()?;
    let adapter = instance.request_adapter(&RequestAdapterOptions::default())?;
    let info = adapter.get_info();
    println!(
        "adapter: {} ({:?}, {:?})",
        info.name, info.backend, info.device_type
    );
    if info.name.to_lowercase().contains("paravirtual") {
        println!("paravirtual device: shader texture accesses are unreliable; not measuring");
        return Ok(());
    }
    let (device, queue) = adapter
        .request_runtime(&RuntimeDescriptor::default())
        .map(ephekta::ngpu::api::Device::new)??;
    let mut fx = Ephekta::new(&device, &queue)?;

    // One uploaded source texture, composited `layers` times.
    let texture = device.create_texture(&TextureDesc {
        label: Some("perf-source"),
        width: size[0],
        height: size[1],
        format: TextureFormat::Rgba8Unorm,
        kind: TextureKind::DirectInterpolated,
        flags: TextureFlags::COPY_SRC,
        mip_levels: 1,
    })?;
    let pixels = vec![128_u8; (size[0] * size[1] * 4) as usize];
    queue.write_texture(
        &texture,
        &pixels,
        &TextureDataLayout {
            mip_level: 0,
            x: 0,
            y: 0,
            width: size[0],
            height: size[1],
        },
    )?;

    let desc = FrameDesc {
        size,
        working: WorkingSpace::Linear709,
        output: Output::SdrSrgb,
        tone_map: ToneMap::Auto,
    };
    let run_frame =
        |fx: &mut Ephekta| -> Result<(Duration, ephekta::OutputFrame), Box<dyn std::error::Error>> {
            let mut frame = fx.begin(desc)?;
            for _ in 0..layers {
                frame.layer(
                    LayerSource::Rgba(&texture),
                    ColorMeta::srgb_full(),
                    Transform::identity(),
                    Blend::Normal,
                    0.5,
                )?;
            }
            frame.effect(Effect::Bloom {
                threshold: 0.8,
                knee: 0.5,
                strength: 0.5,
                levels: 5,
            })?;
            frame.effect(Effect::Grade {
                lift: [0.0; 3],
                gamma: [1.0; 3],
                gain: [1.0; 3],
                saturation: 1.1,
            })?;
            frame.taa(TaaOptions::default())?;
            let start = Instant::now();
            let out = frame.finish()?;
            Ok((start.elapsed(), out))
        };

    // Warmup: pipeline creation, pool growth, scratch allocation.
    for _ in 0..5 {
        let (_, out) = run_frame(&mut fx)?;
        out.wait_timeout(&fx, Duration::from_secs(60))?;
    }
    let gpu_before = queue.gpu_timing();

    let mut cpu_total = Duration::ZERO;
    let mut in_flight = Vec::new();
    let wall_start = Instant::now();
    for _ in 0..frames {
        let (cpu, out) = run_frame(&mut fx)?;
        cpu_total += cpu;
        in_flight.push(out);
        if in_flight.len() >= 3 {
            let oldest = in_flight.remove(0);
            oldest.wait_timeout(&fx, Duration::from_secs(60))?;
        }
    }
    for out in in_flight {
        out.wait_timeout(&fx, Duration::from_secs(60))?;
    }
    let wall = wall_start.elapsed();
    let gpu_after = queue.gpu_timing();

    let per_frame = |total: Duration| total.as_secs_f64() * 1000.0 / f64::from(frames);
    println!(
        "{}x{} layers={layers} bloom+grade+taa frames={frames}",
        size[0], size[1]
    );
    println!(
        "wall ms/frame: {:.3} ({:.1} fps)",
        per_frame(wall),
        1000.0 / per_frame(wall)
    );
    println!("cpu encode+submit ms/frame: {:.3}", per_frame(cpu_total));
    let gpu_ns = gpu_after.busy_ns.saturating_sub(gpu_before.busy_ns);
    if gpu_ns > 0 {
        println!(
            "gpu busy ms/frame: {:.3}",
            Duration::from_nanos(gpu_ns).as_secs_f64() * 1000.0 / f64::from(frames)
        );
    } else {
        println!("gpu busy ms/frame: n/a (ngpu gpu_timing is Metal-only today)");
    }
    let (count, bytes) = fx.scratch_pool_stats();
    println!("scratch pool retained: {count} buffers, {bytes} bytes");
    Ok(())
}
