# ephekta

Rendering, compositing, and effects layer between Zexium (Rust video
editor) and ngpu.

Input is "texture + color metadata"; output is the same. Compositing
happens in a linear working space (`Rgba16Float`), with ACES/AgX tone
mapping and sRGB/PQ/HLG conversion at the final stage. `Frame::finish`
returns a pooled output texture; `Frame::finish_to` writes the finished
frame into a caller-owned texture (`Rgba16Float` / `Rgba32Float` /
`Rgba8Unorm` / `Bgra8Unorm`) for presentation or encoding.

See [PLAN.md](PLAN.md). Phases 0-6 implemented: compositing, zero-copy
import, geometry/SDF/OIT, post, lighting/RT/SVGF, hybrid GI,
depth of field / motion blur, TAA + spatial upscale.
