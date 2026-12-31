import ngpu_std;

// Computer-vision kernels: gray conversion, bilinear resize, and
// Gaussian pyramid downsampling (slice 1); FAST and Harris corner
// response maps (slice 2).
//
// Algorithms adapted from kornia-rs (https://github.com/kornia/kornia-rs),
// licensed under the Apache License, Version 2.0. This is a rewrite in
// Slang compute, not a copy of the kornia-rs source: BT.601 luma weights,
// half-pixel bilinear sampling, and the 1-4-6-4-1 pyramid kernel with
// BORDER_REFLECT_101 edges follow the kornia-imgproc reference, as do
// the FAST segment test (16-pixel Bresenham ring, radius 3, response
// = sum of absolute ring differences when an arc passes) and the
// Harris response (Sobel gradients scaled by 1/8, 3x3 structure
// tensor box sum, det - k*trace^2 clamped at zero).
//
// Modes: 0 gray (src RGBA -> dst R), 1 resize bilinear (src R -> dst R),
// 2 pyr-down (src R -> dst R, dst is ceil(src / 2)),
// 3 FAST response (param = threshold bits, aux = arc length),
// 4 Harris response (param = k bits).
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

// FAST response at one pixel: zero within 3 pixels of the border
// (the ring must fit), zero unless at least `arc` consecutive ring
// pixels are all brighter than center+threshold or all darker
// than center-threshold, else the sum of absolute differences
// over the whole ring (the kornia-imgproc score).
float fast_response(Interpolated<float4> src, int2 p, uint2 size,
                    float threshold, uint arc) {
    if (p.x < 3 || p.y < 3 || p.x >= int(size.x) - 3
        || p.y >= int(size.y) - 3) {
        return 0.0;
    }
    static const int2 RING[16] = {
        int2(3, 0), int2(3, 1), int2(2, 2), int2(1, 3),
        int2(0, 3), int2(-1, 3), int2(-2, 2), int2(-3, 1),
        int2(-3, 0), int2(-3, -1), int2(-2, -2), int2(-1, -3),
        int2(0, -3), int2(1, -3), int2(2, -2), int2(3, -1)
    };
    float center = src.Load(int3(p, 0)).r;
    float ring[16];
    float sum = 0.0;
    for (int i = 0; i < 16; i++) {
        ring[i] = src.Load(int3(p + RING[i], 0)).r;
        sum += abs(ring[i] - center);
    }
    for (int side = 0; side < 2; side++) {
        uint run = 0u;
        for (uint l = 0u; l < 15u + arc; l++) {
            float v = ring[l % 16u];
            bool pass = side == 0 ? v > center + threshold
                                  : v < center - threshold;
            run = pass ? run + 1u : 0u;
            if (run >= arc) { return sum; }
        }
    }
    return 0.0;
}

// Structure tensor (Ix^2, Iy^2, Ix*Iy) at one pixel from Sobel
// gradients scaled by 1/8; zero on the 1-pixel border, matching
// the kornia-imgproc Harris accumulation buffers.
float3 tensor_at(Interpolated<float4> src, int2 p, uint2 size) {
    if (p.x < 1 || p.y < 1 || p.x >= int(size.x) - 1
        || p.y >= int(size.y) - 1) {
        return float3(0.0);
    }
    float v11 = load_r(src, p + int2(-1, -1), size);
    float v12 = load_r(src, p + int2(0, -1), size);
    float v13 = load_r(src, p + int2(1, -1), size);
    float v21 = load_r(src, p + int2(-1, 0), size);
    float v23 = load_r(src, p + int2(1, 0), size);
    float v31 = load_r(src, p + int2(-1, 1), size);
    float v32 = load_r(src, p + int2(0, 1), size);
    float v33 = load_r(src, p + int2(1, 1), size);
    float dx = ((v13 + 2.0 * v23 + v33) - (v11 + 2.0 * v21 + v31))
             * 0.125;
    float dy = ((v31 + 2.0 * v32 + v33) - (v11 + 2.0 * v12 + v13))
             * 0.125;
    return float3(dx * dx, dy * dy, dx * dy);
}

// Harris response: 3x3 box sum of the structure tensor, then
// max(0, det - k * trace^2). Zero on the 1-pixel border.
float harris_response(Interpolated<float4> src, int2 p, uint2 size,
                      float k) {
    if (p.x < 1 || p.y < 1 || p.x >= int(size.x) - 1
        || p.y >= int(size.y) - 1) {
        return 0.0;
    }
    float3 m = float3(0.0);
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            m += tensor_at(src, p + int2(dx, dy), size);
        }
    }
    float det = m.x * m.y - m.z * m.z;
    float trace = m.x + m.y;
    return max(0.0, det - k * trace * trace);
}

[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_main(DirectSpatial<float> dst, Interpolated<float4> src,
             uint width, uint height, uint src_width, uint src_height,
             uint mode, uint param_bits, uint aux, ThreadId id) {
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
    } else if (mode == 2u) {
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
    } else if (mode == 3u) {
        result = fast_response(src, int2(id.xy), src_size,
                               asfloat(param_bits), aux);
    } else {
        result = harris_response(src, int2(id.xy), src_size,
                                 asfloat(param_bits));
    }
    dst[id.xy] = result;
}
