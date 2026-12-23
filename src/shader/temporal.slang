import ngpu_std;

// Temporal resolve + spatial upscale (Phase 6).
// mode 0: TAA. dst/src/history all frame size; history clamped to the
//   current 3x3 neighborhood, blended by alpha (current weight).
// mode 1: upscale. dst is target size, src is frame size, history
//   unused (bound to src). Catmull-Rom bicubic plus detail boost:
//   result = bicubic + (bicubic - bilinear) * sharpness.

float4 load_clamp(Interpolated<float4> tex, int2 p, uint2 size) {
    int2 c = clamp(p, int2(0, 0), int2(size) - 1);
    return tex.Load(int3(c, 0));
}

float4 sample_bilinear(Interpolated<float4> tex, float2 uv, uint2 size) {
    float2 p = uv * float2(size) - 0.5;
    int2 base = int2(floor(p));
    float2 f = p - float2(base);
    float4 a = load_clamp(tex, base, size);
    float4 b = load_clamp(tex, base + int2(1, 0), size);
    float4 c = load_clamp(tex, base + int2(0, 1), size);
    float4 d = load_clamp(tex, base + int2(1, 1), size);
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

float4 catmull_rom(float4 p0, float4 p1, float4 p2, float4 p3, float t) {
    float t2 = t * t;
    float t3 = t2 * t;
    return 0.5 * ((2.0 * p1) + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
}

float4 sample_bicubic(Interpolated<float4> tex, float2 uv, uint2 size) {
    float2 p = uv * float2(size) - 0.5;
    int2 base = int2(floor(p));
    float2 f = p - float2(base);
    float4 rows[4];
    for (int j = 0; j < 4; j++) {
        float4 c0 = load_clamp(tex, base + int2(-1, j - 1), size);
        float4 c1 = load_clamp(tex, base + int2(0, j - 1), size);
        float4 c2 = load_clamp(tex, base + int2(1, j - 1), size);
        float4 c3 = load_clamp(tex, base + int2(2, j - 1), size);
        rows[j] = catmull_rom(c0, c1, c2, c3, f.x);
    }
    return catmull_rom(rows[0], rows[1], rows[2], rows[3], f.y);
}

[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_main(DirectSpatial<float4> dst, Interpolated<float4> src,
             Interpolated<float4> history,
             uint width, uint height, uint src_width, uint src_height,
             uint mode, uint alpha_bits, uint sharpness_bits, ThreadId id) {
    if (id.x >= width || id.y >= height) { return; }
    uint2 size = uint2(width, height);
    uint2 src_size = uint2(src_width, src_height);
    float4 result;
    if (mode == 0u) {
        float alpha = asfloat(alpha_bits);
        float4 current = load_clamp(src, int2(id.xy), src_size);
        float4 lo = current;
        float4 hi = current;
        for (int j = -1; j <= 1; j++) {
            for (int i = -1; i <= 1; i++) {
                float4 n = load_clamp(src, int2(id.xy) + int2(i, j), src_size);
                lo = min(lo, n);
                hi = max(hi, n);
            }
        }
        float4 hist = clamp(load_clamp(history, int2(id.xy), src_size), lo, hi);
        result = lerp(hist, current, alpha);
    } else {
        float sharpness = asfloat(sharpness_bits);
        float2 uv = (float2(id.xy) + 0.5) / float2(size);
        float4 bicubic = sample_bicubic(src, uv, src_size);
        float4 bilinear = sample_bilinear(src, uv, src_size);
        result = bicubic + (bicubic - bilinear) * sharpness;
        result.a = clamp(result.a, 0.0, 1.0);
    }
    dst[id.xy] = result;
}
