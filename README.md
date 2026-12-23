# ephekta

Rendering, compositing, and effects layer between Zexium (Rust video
editor) and ngpu.

Input is "texture + color metadata"; output is the same. Compositing
happens in a linear working space (`Rgba16Float`), with ACES/AgX tone
mapping and sRGB/PQ/HLG conversion at the final stage.

See [PLAN.md](PLAN.md). Phase 1 (one-frame vertical slice) implemented.
