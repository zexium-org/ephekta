import ngpu_std;

// Computer-vision foundation kernels (slice 1): gray conversion,
// bilinear resize, and Gaussian pyramid downsampling.
//
// Algorithms adapted from kornia-rs (https://github.com/kornia/kornia-rs),
// licensed under the Apache License, Version 2.0. This is a rewrite in
// Slang compute, not a copy of the kornia-rs source: BT.601 luma weights,
// half-pixel bilinear sampling, and the 1-4-6-4-1 pyramid kernel with
// BORDER_REFLECT_101 edges follow the kornia-imgproc reference.
//
// Modes: 0 gray (src RGBA -> dst R), 1 resize bilinear (src R -> dst R),
// 2 pyr-down (src R -> dst R, dst is ceil(src / 2)).
// The destination is a single-channel float texture; the source is read
// as float4 so one signature serves RGBA and R inputs (an R texture
// loads as (value, 0, 0, 1)).

float load_r(Interpolated<float4> src, int2 p, uint2 size) {
    int2 c = clamp(p, int2(0, 0), int2(size) - 1);
    return src.Load(int3(c, 0)).r;
}

// BORDER_REFLECT_101 index mapping: -1 -> 1, size -> size - 2.
int reflect_101(int i, int size) {
    if (size <= 1) { return 0; }
    int period = 2 * size - 2;
    int m = i % period;
    if (m < 0) { m += period; }
    return m < size ? m : period - m;
}

float load_reflect(Interpolated<float4> src, int2 p, uint2 size) {
    int2 c = int2(reflect_101(p.x, int(size.x)),
                  reflect_101(p.y, int(size.y)));
    return src.Load(int3(c, 0)).r;
}

[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_main(DirectSpatial<float> dst, Interpolated<float4> src,
             uint width, uint height, uint src_width, uint src_height,
             uint mode, ThreadId id) {
    if (id.x >= width || id.y >= height) { return; }
    uint2 src_size = uint2(src_width, src_height);
    float result = 0.0;

    if (mode == 0u) {
        float3 rgb = src.Load(int3(int2(id.xy), 0)).rgb;
        result = dot(rgb, float3(0.299, 0.587, 0.114));
    } else if (mode == 1u) {
        // Half-pixel convention: dst pixel centers map into src space.
        float2 s = (float2(id.xy) + 0.5) * float2(src_size)
                 / float2(width, height) - 0.5;
        s = clamp(s, float2(0.0), float2(src_size) - 1.0);
        int2 base = int2(floor(s));
        float2 f = s - float2(base);
        float a = load_r(src, base, src_size);
        float b = load_r(src, base + int2(1, 0), src_size);
        float c = load_r(src, base + int2(0, 1), src_size);
        float d = load_r(src, base + int2(1, 1), src_size);
        result = lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
    } else {
        // 1-4-6-4-1 separable kernel centered on (2x, 2y), /16 per axis.
        static const float W[5] = { 1.0, 4.0, 6.0, 4.0, 1.0 };
        int2 center = int2(id.xy) * 2;
        float sum = 0.0;
        for (int j = -2; j <= 2; j++) {
            float row = 0.0;
            for (int i = -2; i <= 2; i++) {
                row += W[i + 2] * load_reflect(src, center + int2(i, j),
                                                src_size);
            }
            sum += W[j + 2] * row;
        }
        result = sum / 256.0;
    }
    dst[id.xy] = result;
}
