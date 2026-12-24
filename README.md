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
`Bgra8Unorm`) for presentation or encoding and returns the metadata
and fence (`Frame::finish_to_and_wait` waits).

See [PLAN.md](PLAN.md). Phases 0-6 implemented: compositing, zero-copy
import, geometry/SDF/OIT, post, lighting/RT/SVGF, hybrid GI,
depth of field / motion blur, TAA + spatial upscale.
