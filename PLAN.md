# ephekta implementation plan

Direction: `zexium -> ephekta -> ngpu`, one way only. ephekta is the
rendering/compositing/effects layer; editor features belong to Zexium,
GPU abstraction to ngpu. Performance first; not a safe wgpu-style API.
All 16 items get done; order follows dependencies.

## Boundaries

- ephekta: color conversion, compositing, geometry, lighting/RT, post,
  frame graph, resource pool policy
- Zexium: timeline, decoding, UI, project, export control
- ngpu: device/queue, bindless, barriers (declare_uses), pipelines,
  RT acceleration structures, surface, external memory import
- Input: texture + color metadata (primaries/transfer/range/matrix).
  Decoding method is unknown here
- Output: texture + color metadata. Present/encode is the caller's job

## Phases

### Phase 0: foundation (done)
- Crate skeleton, CI, ngpu git dependency (always latest, lock gitignored)
- Minimal frame graph, Rgba16Float intermediate pool
- Empty frame passes on 3-OS CI

### Phase 1: one-frame vertical slice (items 1, 2, 3 core)
- NV12/P010/YUV420P sampling + BT.601/709/2020 conversion (limited/full)
- Linear compositing, 8 blend modes (normal/add/screen/multiply/overlay/
  lighten/darken/masks)
- ACES/AgX + sRGB/PQ/HLG output
- Verification: pixel match against CPU reference, known color vectors

### Phase 2: zero-copy input (item 1 complete)
- dma-buf / Win32Shared / IOSurface import (add to ngpu if missing)
- Verification: import -> composite on real hardware, zero copies in
  profiler; CI uses mock import

### Phase 3: geometry (items 4, 5, 6)
- GPU-driven instancing + mesh shader culling, SDF text/shapes, OIT
- Verification: 100k instances, CPU record time and draw count baselined

### Phase 4: post (items 12, 14, 15)
- Bloom (dual filter), blur/distortion set, 3D LUT / wheels / curves / HSL
- Verification: CPU reference error, 4K GPU time

### Phase 5: lighting/RT (items 7, 8, 10, 11)
- Visibility buffer, RT soft shadows, reflection/refraction, SVGF
- Prerequisite: ngpu DX12 ray_query crash root cause (unresolved)
- Verification: same scene on WARP/Metal/lavapipe, noise and frame time

### Phase 6: GI, DoF, upscaling (items 9, 13, 16) (done)
- Hybrid GI: emissive quads as area lights (form factor + analytic
  occlusion), SVGF-denoised; screen-space-only GI rejected (cannot
  see off-frame emissive layers)
- DoF (CoC gather, disc/polygon bokeh) and velocity motion blur as
  post effects with caller-supplied depth/velocity textures
- TAA (neighborhood-clamped history, Halton jitter helper) and own
  spatial upscale (Catmull-Rom + detail boost); FSR not ported, so
  no license question. Quality measured via `temporal::psnr`

## ngpu gaps (fill in this order)

1. External memory/texture import (dma-buf etc.) - Phase 2 prerequisite
2. DX12 ray_query AV root cause - Phase 5 prerequisite
3. YCbCr sampler support check; manual shader conversion as fallback
4. Declare-miss detection (validation only)
5. Storage stride align-8 omission (found via contixion glyphs)

## CI

- 3 OS: lavapipe (Linux container) / WARP (Windows) / Metal (macOS),
  all runners `*-latest`
- No rust-cache. Cargo.lock gitignored, ngpu always latest
- fmt / strict clippy (ngpu level) / test / docs.
  `EPHEKTA_REQUIRE_GPU=1` forbids GPU test skips
- Pixel tests compare against the CPU reference

## Risks

- Slang latest-tracking can redden CI externally (seen in contixion);
  accepted policy
- RT differs across WARP/Metal hardware; Phase 5 is diagnosis-first,
  no guess fixes
- FSR port needs license check first; own TAA as fallback
- Color conversion errors silently break everything; Phase 1 vectors
  are the priority
- Performance baselines are numeric per phase, regressions caught in CI
