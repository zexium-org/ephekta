//! Frame-time measurement for a 4K-class composite workload.
//!
//! Usage: `cargo run --release --example perf_4k -- [width height frames layers scenario]`
//! Defaults: 3840x2160, 120 frames, 4 layers, `composite` scenario.
//!
//! Scenarios:
//! - `composite`: layers + bloom + grade + TAA (the default).
//! - `layers`: layers only, no effects or temporal work.
//! - `effects`: layers + bloom + grade, no TAA.
//! - `lighting`: lit quads with SVGF denoising (`layers` is the
//!   quad count), no compositing layers or effects.
//!
//! What is measured, and what is not:
//! - `wall ms/frame`: submit-to-completion throughput with up to 3
//!   frames in flight. This is the number that decides 60 fps.
//! - `cpu encode+submit ms/frame`: distribution (mean/min/median/
//!   p95/max) of `FrameStats::cpu_encode_submit` across frames.
//! - `frame stats`: the last frame's structural counts (passes,
//!   dispatches, workgroups, acquisitions), so a timing change can
//!   be told apart from an encoding change.
//! - `gpu busy ms/frame`: ngpu's accumulated GPU time, which only
//!   Metal populates today; elsewhere it prints `n/a` rather than a
//!   guessed value.
//!
//! Software adapters (lavapipe, WARP) execute on CPU: their numbers
//! say nothing about real GPU performance. The adapter is printed
//! so the numbers are never read out of context.

use std::time::{Duration, Instant};

use ephekta::ngpu::api::device::{
    AdapterRequestDesc, Device, Instance, Queue, RuntimeDesc, SlotPolicy,
};
use ephekta::ngpu::api::resource::{
    DirectInterpolatedKind, Extent2D, MipLevels, StorageFormat, TextureDataLayout, TextureDesc,
    TextureFlags, TextureFormat,
};
use ephekta::{
    Blend, ColorMeta, Effect, Ephekta, FrameDesc, LayerSource, Light, LightingOptions, LitQuad,
    TaaOptions, Transform,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scenario {
    Composite,
    Layers,
    Effects,
    Lighting,
}

impl Scenario {
    fn parse(name: &str) -> Option<Self> {
        match name {
            "composite" => Some(Self::Composite),
            "layers" => Some(Self::Layers),
            "effects" => Some(Self::Effects),
            "lighting" => Some(Self::Lighting),
            _ => None,
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Composite => "composite",
            Self::Layers => "layers",
            Self::Effects => "effects",
            Self::Lighting => "lighting",
        }
    }
}

fn arg(index: usize, default: u32) -> u32 {
    std::env::args()
        .nth(index)
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let size = [arg(1, 3840), arg(2, 2160)];
    let frames = arg(3, 120).max(1);
    let layers = arg(4, 4).max(1);
    let scenario_name = std::env::args()
        .nth(5)
        .unwrap_or_else(|| "composite".into());
    let Some(scenario) = Scenario::parse(&scenario_name) else {
        eprintln!(
            "unknown scenario {scenario_name:?}: expected composite, layers, effects, or lighting"
        );
        std::process::exit(2);
    };

    let instance = Instance::new()?;
    let adapter = instance.request_adapter(&AdapterRequestDesc::default())?;
    let info = adapter.get_info();
    println!(
        "adapter: {} ({:?}, {:?})",
        info.name, info.backend, info.device_type
    );
    if info.name.to_lowercase().contains("paravirtual") {
        println!("paravirtual device: shader texture accesses are unreliable; not measuring");
        return Ok(());
    }
    let runtime = adapter.request_runtime(&RuntimeDesc::default())?;
    Device::with(runtime, |device, queue| {
        run(&device, &queue, size, frames, layers, scenario)
    })?
}

#[expect(clippy::too_many_lines)]
fn run<'d>(
    device: &Device<'d>,
    queue: &Queue<'d>,
    size: [u32; 2],
    frames: u32,
    layers: u32,
    scenario: Scenario,
) -> Result<(), Box<dyn std::error::Error>> {
    let fx = Ephekta::new(device, queue)?;

    // One uploaded source texture, composited `layers` times.
    let texture = device
        .create_texture(
            SlotPolicy::Wait,
            &TextureDesc {
                label: Some("perf-source"),
                extent: Extent2D::new(
                    std::num::NonZeroU32::new(size[0]).ok_or("zero width")?,
                    std::num::NonZeroU32::new(size[1]).ok_or("zero height")?,
                ),
                kind: DirectInterpolatedKind {
                    format: StorageFormat::from_texture_format(TextureFormat::Rgba8Unorm)
                        .ok_or("storage format")?,
                },
                flags: TextureFlags::COPY_SRC,
                mip_levels: MipLevels::ONE,
            },
        )?
        .erase_kind();
    let pixels = vec![128_u8; (size[0] * size[1] * 4) as usize];
    queue.write_texture_sync(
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

    let desc = FrameDesc::new(size);
    // Lighting scenario geometry: `layers` quads in a row, scaled
    // to the frame so the same relative scene renders at any size.
    #[expect(clippy::cast_precision_loss)]
    let quads: Vec<LitQuad> = (0..layers)
        .map(|i| {
            let fx = (i as f32 + 0.5) / layers as f32;
            LitQuad::new(
                [size[0] as f32 * fx, size[1] as f32 * 0.5, 10.0],
                [size[0] as f32 * 0.2, size[1] as f32 * 0.4],
                [1.0; 3],
            )
        })
        .collect();
    let lights = [Light::Directional {
        direction: [0.0, 0.0, 1.0],
        color: [1.0; 3],
        intensity: 1.0,
        radius: 0.0,
    }];
    let run_frame =
        |fx: &Ephekta<'d>| -> Result<ephekta::OutputFrame<'d>, Box<dyn std::error::Error>> {
            let mut frame = fx.begin(desc)?;
            if scenario == Scenario::Lighting {
                frame.lighting(&quads, &lights, LightingOptions::default())?;
            } else {
                for _ in 0..layers {
                    frame.layer(
                        LayerSource::Rgba(&texture),
                        ColorMeta::srgb_full(),
                        Transform::identity(),
                        Blend::Normal,
                        0.5,
                    )?;
                }
                if scenario != Scenario::Layers {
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
                }
                if scenario == Scenario::Composite {
                    frame.taa(TaaOptions::default())?;
                }
            }
            Ok(frame.finish()?)
        };

    // Warmup: pipeline creation, pool growth, scratch allocation.
    for _ in 0..5 {
        let out = run_frame(&fx)?;
        out.wait_timeout(&fx, Duration::from_secs(60))?;
    }
    let gpu_before = queue.gpu_timing();

    let mut cpu_times = Vec::with_capacity(frames as usize);
    let mut last_stats = None;
    let mut in_flight = Vec::new();
    let wall_start = Instant::now();
    for _ in 0..frames {
        let out = run_frame(&fx)?;
        cpu_times.push(out.stats().cpu_encode_submit);
        last_stats = Some(out.stats());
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
        "{}x{} scenario={} layers={layers} frames={frames}",
        size[0],
        size[1],
        scenario.name()
    );
    println!(
        "wall ms/frame: {:.3} ({:.1} fps)",
        per_frame(wall),
        1000.0 / per_frame(wall)
    );
    cpu_times.sort_unstable();
    let ms = |d: Duration| d.as_secs_f64() * 1000.0;
    let percentile = |p: f64| {
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        let index = ((cpu_times.len() as f64 - 1.0) * p).round() as usize;
        ms(cpu_times.get(index).copied().unwrap_or_default())
    };
    let cpu_mean = cpu_times.iter().sum::<Duration>().as_secs_f64() * 1000.0 / f64::from(frames);
    println!(
        "cpu encode+submit ms/frame: mean {cpu_mean:.3} min {:.3} median {:.3} p95 {:.3} max {:.3}",
        ms(cpu_times.first().copied().unwrap_or_default()),
        percentile(0.5),
        percentile(0.95),
        ms(cpu_times.last().copied().unwrap_or_default()),
    );
    if let Some(stats) = last_stats {
        println!(
            "frame stats: ops={} passes={} dispatches={} workgroups={} pooled_acquired={} ({} bytes) scratch={} (created {}, reused {}) pipelines_created={}",
            stats.recorded_ops,
            stats.passes,
            stats.dispatches,
            stats.workgroups,
            stats.pooled_textures_acquired,
            stats.pooled_texture_bytes_acquired,
            stats.scratch_buffers,
            stats.scratch_buffers_created,
            stats.scratch_buffers_reused,
            stats.pipelines_created,
        );
        println!(
            "texture pool: live {} bytes, pooled {} bytes, budget {} bytes",
            stats.pool.live_bytes, stats.pool.pooled_bytes, stats.pool.budget_bytes
        );
    }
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
