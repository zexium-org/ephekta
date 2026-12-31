import ngpu_std;

// Computer-vision depth processing (slice 5): flying-pixel
// flagging and masked invalidation over gray (R32Float) depth
// images in metres. A sample is a measurement iff it is finite
// and positive; 0, negative values, infinities, and NaN are
// missing (the kornia-imgproc depth validity rule).
//
// Mode 0 flags flying pixels: for a valid pixel d, let n be
// the number of valid samples in its 3x3 window (itself
// included, borders replicated) and m their upper median
// (rank n/2 of the sorted valid samples). The pixel is
// flagged (1.0) when n < min_valid or
// |d - m| > max(abs_threshold, rel_threshold * d); every other
// pixel, invalid ones included, gets 0.0. This is
// kornia-imgproc's flying_pixel_mask rule, with a float mask
// (1.0/0.0) instead of its u8 mask (255/0).
//
// Mode 1 invalidates: dst is src with every pixel whose mask
// value is non-zero replaced by NaN, as kornia-imgproc's
// invalidate_masked_depth does for f32 depth. Unmasked pixels
// are copied unchanged, holes included.
//
// Adapted from kornia-rs (https://github.com/kornia/kornia-rs),
// licensed under the Apache License, Version 2.0, rewritten in
// Slang compute for ephekta's texture types.

bool valid_depth(float d) {
    // Finite and positive; NaN fails the first compare, +inf
    // the second (kornia's ordered-compare form).
    return d > 0.0 && d < asfloat(0x7f800000u);
}

float load_replicate(Interpolated<float4> src, int2 p, uint2 size) {
    int2 c = clamp(p, int2(0, 0), int2(size) - 1);
    return src.Load(int3(c, 0)).r;
}

[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_main(DirectSpatial<float> dst, Interpolated<float4> src,
             Interpolated<float4> mask,
             uint width, uint height, uint mode,
             uint abs_bits, uint rel_bits, uint min_valid,
             ThreadId id) {
    if (id.x >= width || id.y >= height) { return; }
    int2 p = int2(id.xy);
    float d = src.Load(int3(p, 0)).r;
    if (mode == 1u) {
        float m = mask.Load(int3(p, 0)).r;
        dst[id.xy] = m != 0.0 ? asfloat(0x7fc00000u) : d;
        return;
    }
    if (!valid_depth(d)) {
        dst[id.xy] = 0.0;
        return;
    }
    // Collect the valid window samples (replicated borders) and
    // insertion-sort them; the upper median is rank n/2.
    float values[9];
    uint n = 0u;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            float v = load_replicate(src, p + int2(dx, dy),
                                     uint2(width, height));
            if (valid_depth(v)) {
                uint j = n;
                while (j > 0u && values[j - 1u] > v) {
                    values[j] = values[j - 1u];
                    j -= 1u;
                }
                values[j] = v;
                n += 1u;
            }
        }
    }
    float median = values[n / 2u];
    float limit = max(asfloat(abs_bits), asfloat(rel_bits) * d);
    bool flagged = n < min_valid || abs(d - median) > limit;
    dst[id.xy] = flagged ? 1.0 : 0.0;
}
