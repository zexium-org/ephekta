# ephekta

Rendering, compositing, and effects layer between Zexium (Rust video
editor) and ngpu.

Input is "texture + color metadata"; output is the same. Compositing
happens in a linear working space (`Rgba16Float`), with ACES/AgX tone
mapping and sRGB/PQ/HLG conversion at the final stage. `Frame::finish`
submits without waiting and returns a pooled output texture with its
metadata and completion fence (`Frame::finish_and_wait` is the
synchronous form); `Frame::finish_to` writes the finished frame into
a caller-owned texture (`Rgba16Float` / `Rgba32Float` / `Rgba8Unorm` /
`Bgra8Unorm`) for presentation and returns the metadata
and fence (`Frame::finish_to_and_wait` waits). For encoding,
`Frame::finish_planar` writes NV12/YUV420P/P010 planes (RGB-to-YCbCr
with matrix/range/transfer from `PlanarOutputDesc`, chroma
downsampled at the sited position, 10-bit for P010) into newly
allocated plane textures, and `Frame::finish_to_planar` writes into
caller-owned plane textures; both return metadata and fence, and
the finished size must be even. Recorded operations
(layers, instances, lighting, effects, TAA, upscale) execute in
recording order, so effects can be applied per layer by recording
them between layers; operations after an upscale run at the target
size.

See [PLAN.md](PLAN.md). Phases 0-6 implemented: compositing, zero-copy
import, geometry/SDF/OIT, post, lighting/RT/SVGF, hybrid GI,
depth of field / motion blur, TAA + spatial upscale.

## Usage

```rust
use ephekta::ngpu::api::device::{
    AdapterRequestDesc, Device, Instance, RuntimeDesc, SlotPolicy,
};
use ephekta::ngpu::api::resource::{
    DirectInterpolatedKind, Extent2D, MipLevels, StorageFormat, TextureDesc, TextureFlags,
    TextureFormat,
};
use ephekta::{Blend, ColorMeta, Ephekta, FrameDesc, LayerSource, Transform};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let instance = Instance::new()?;
    let adapter = instance.request_adapter(&AdapterRequestDesc::default())?;
    let runtime = adapter.request_runtime(&RuntimeDesc::default())?;
    // ephekta types carry ngpu's device brand `'d`; everything
    // lives inside `Device::with`.
    Device::with(runtime, |device, queue| {
        let fx = Ephekta::new(&device, &queue)?;

        // A caller-owned ngpu texture (decoder output, uploaded
        // image, ...); its color metadata travels with it. Kinds
        // are erased for ephekta storage with `erase_kind()`.
        let texture = device
            .create_texture(
                SlotPolicy::Wait,
                &TextureDesc {
                    label: Some("source"),
                    extent: Extent2D::new(
                        std::num::NonZeroU32::new(1280).expect("nonzero"),
                        std::num::NonZeroU32::new(720).expect("nonzero"),
                    ),
                    kind: DirectInterpolatedKind {
                        format: StorageFormat::from_texture_format(TextureFormat::Rgba8Unorm)
                            .expect("storage format"),
                    },
                    flags: TextureFlags::COPY_SRC,
                    mip_levels: MipLevels::ONE,
                },
            )?
            .erase_kind();
        let mut frame = fx.begin(FrameDesc::new([1920, 1080]))?;
        frame.layer(
            LayerSource::Rgba(&texture),
            ColorMeta::srgb_full(),
            Transform::fit_contain([1920, 1080], [1280.0, 720.0]),
            Blend::Normal,
            1.0,
        )?;
        // Submits without waiting; `out.texture()`, `out.meta()`, and
        // `out.fence()` describe the finished frame.
        let out = frame.finish()?;
        out.wait(&fx)?;
        Ok::<(), Box<dyn std::error::Error>>(())
    })?
}
```

Compute pipelines are compiled lazily on first use, not in
`Ephekta::new`: a compositing-only caller never compiles the
geometry, lighting, or temporal shaders, and shader errors
surface from the first `Frame::finish` (or `read_pixels`) that
needs the pipeline. Instances on the same device can share
compiled pipelines through `Ephekta::pipeline_cache` +
`Ephekta::with_pipeline_cache` (preview + export), while pools
and temporal history stay per-instance.

Public enums and the option/description structs are
`#[non_exhaustive]`: construct structs through their constructors
and `with_*` methods (fields stay public for reading and
adjustment) and match enums with a wildcard arm, so new variants
and fields are non-breaking. `ephekta::ngpu` re-exports the ngpu
this crate was built against; it deliberately tracks ngpu's latest
main with no version pin, so ngpu API changes flow through.

`Ephekta::begin` takes `&self`: several frames can be recorded at
the same time from one context and finished in any order. Temporal
history (TAA/SVGF) is shared and is consumed and replaced at
`finish` time, so finish order defines the history chain;
interleaving two temporal streams on one context mixes their
history. Use separate contexts, or `reset_history` between
finishes, when streams must stay independent.

## Testing

GPU tests (`tests/gpu.rs`, `tests/lighting.rs`, `tests/phase6.rs`,
`tests/post.rs`, `tests/history_reset.rs`, `tests/frame_stats.rs`)
skip when no adapter is
available; CI sets `EPHEKTA_REQUIRE_GPU=1` on Windows/macOS and in
the lavapipe job so a missing adapter fails there. The lavapipe job
runs only `--test gpu`, so on Linux `tests/gpu.rs` also includes the
post, lighting, phase 6, history-reset, and frame-stats test files
as modules;
that is what makes those tests run on lavapipe at all. One
exception: on the Apple Paravirtual device (hosted macOS CI) the GPU tests always skip, even with
`EPHEKTA_REQUIRE_GPU=1`. Shader texture accesses do not land reliably
on that device — a raw-Metal control with no ngpu code failed 32/32
while CPU upload + blit readback and buffer-writing kernels passed
32/32 (ngpu #108/#109) — and every ephekta GPU test is shader texture
access, so none of them can be judged there. They still run on real
hardware; a green macOS CI run therefore does not cover GPU rendering.

Ray-query shadows are covered by `ray_query_shadow` in
`tests/gpu.rs`, which runs automatically wherever the adapter
reports `RAY_QUERY` — in CI that means WARP (Windows test job) and
lavapipe (gpu job); under `EPHEKTA_REQUIRE_GPU=1` a missing
`RAY_QUERY` feature fails instead of skipping. Zero-copy import is
only verified on its rejection paths in CI (bogus dma-buf,
mismatched plane layout, odd/zero extent): no hosted adapter can
produce a real decoder image, so successful dma-buf / Win32 shared
handle / `IOSurface` import, modifiers, and acquire fences remain
unverified until run against a real producer on real hardware.

## Performance

Every finished frame reports `FrameStats` (`stats()` on
`OutputFrame` / `TargetFrame` / `PlanarOutputFrame`): recorded ops,
passes, dispatches, workgroups, pooled textures/bytes acquired,
scratch buffers created vs reused, pipelines compiled during the
finish, a texture-pool snapshot, and CPU encode+submit time. The
counts are structural, so CI can assert on them to catch
pass/allocation regressions on any adapter.

Per-frame scratch buffers (layer/post params, geometry, lighting) are
pooled in `Ephekta` and reused across frames once the submission that
last used them has completed (`Ephekta::scratch_pool_stats` reports
the retained count/bytes), instead of being created and destroyed
every frame.

Intermediate textures are pooled under a byte budget
(`DEFAULT_POOL_BUDGET`, or `Ephekta::with_pool_budget`;
`Ephekta::texture_pool_stats` reports live/pooled/budget bytes).
When a checkout needs room, retained textures are evicted
oldest-first; the pool never waits and never exceeds the budget.
Only when checked-out bytes alone leave no room does `finish*`
fail with a "texture pool exhausted" error and the frame is not submitted —
holding many output frames while finishing more is how that is
hit, and dropping outputs or raising the budget is the remedy.

Frame time is measured with the `perf_4k` example (3840x2160, layers
+ bloom + grade + TAA by default):

```sh
cargo run --release --example perf_4k -- [width height frames layers scenario]
```

Scenarios: `composite` (default: layers + bloom + grade + TAA),
`layers` (layers only), `effects` (layers + bloom + grade, no
TAA), and `lighting` (lit quads with SVGF, `layers` = quad count).
It prints wall ms/frame (3 frames in flight), the CPU
encode+submit distribution (mean/min/median/p95/max), the last
frame's `FrameStats`, and ngpu GPU-busy ms/frame where available
(Metal only today; `n/a` elsewhere, never estimated). Software
adapters (lavapipe/WARP) run on CPU, so their numbers do not
represent real GPU performance; the adapter name is printed with
the results.
