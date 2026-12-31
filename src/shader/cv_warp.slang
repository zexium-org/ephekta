import ngpu_std;

// Computer-vision geometric transforms (slice 4): affine and
// perspective warp plus generic remap over gray (R32Float)
// images. The host inverts the forward matrix on the CPU, as
// kornia-imgproc's warp_affine / warp_perspective do, and passes
// the inverse rows in the params buffer (three float4 rows; the
// affine form uses the first two). Remap reads the source
// coordinate per destination pixel from the map_x / map_y gray
// images, as kornia-imgproc's remap does.
//
// Sampling follows kornia: pixel centers sit at integer
// coordinates, nearest rounds half away from zero, bilinear
// blends the four neighbours. A source coordinate outside
// [0, src_w) x [0, src_h) (or NaN) yields the border value
// under BorderMode::Constant (kornia's warp/remap rule, with a
// caller-chosen value instead of fixed zero), the clamped edge
// under Replicate, and the reflect-101 coordinate under
// Reflect101. Adapted from kornia-rs
// (https://github.com/kornia/kornia-rs), licensed under the
// Apache License, Version 2.0, rewritten in Slang compute for
// ephekta's texture types.
//
// Modes: 0 affine, 1 perspective, 2 remap. The packed word is
// interpolation (0 nearest, 1 bilinear) in the low byte and
// border mode (0 constant, 1 replicate, 2 reflect-101) above it.

int reflect_101(int i, int size) {
    if (size <= 1) { return 0; }
    int period = 2 * size - 2;
    int m = i % period;
    if (m < 0) { m += period; }
    return m < size ? m : period - m;
}

float load_border(Interpolated<float4> src, int2 p, uint2 size,
                  uint border, float border_value) {
    if (border == 0u) {
        if (p.x < 0 || p.y < 0 || p.x >= int(size.x)
            || p.y >= int(size.y)) {
            return border_value;
        }
        return src.Load(int3(p, 0)).r;
    }
    int2 c = border == 1u
        ? clamp(p, int2(0, 0), int2(size) - 1)
        : int2(reflect_101(p.x, int(size.x)),
               reflect_101(p.y, int(size.y)));
    return src.Load(int3(c, 0)).r;
}

// Sample at a fractional source coordinate. Under the constant
// border the whole coordinate must lie in [0, size) per axis or
// the border value is returned (kornia's warp/remap rule);
// neighbours past the far edge then replicate the edge tap.
float sample_at(Interpolated<float4> src, float2 p, uint2 size,
                uint interpolation, uint border, float border_value) {
    if (border == 0u
        && !(p.x >= 0.0 && p.x < float(size.x)
             && p.y >= 0.0 && p.y < float(size.y))) {
        return border_value;
    }
    if (interpolation == 0u) {
        // Round half away from zero, matching kornia's nearest.
        int2 tap = int2(floor(abs(p) + 0.5))
                 * int2(p.x < 0.0 ? -1 : 1, p.y < 0.0 ? -1 : 1);
        return load_border(src, tap, size, border, border_value);
    }
    float2 base_f = floor(p);
    int2 base = int2(base_f);
    float2 f = p - base_f;
    float a = load_border(src, base, size, border, border_value);
    float b = load_border(src, base + int2(1, 0), size, border,
                          border_value);
    float c = load_border(src, base + int2(0, 1), size, border,
                          border_value);
    float d = load_border(src, base + int2(1, 1), size, border,
                          border_value);
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_main(DirectSpatial<float> dst, Interpolated<float4> src,
             Interpolated<float4> map_x, Interpolated<float4> map_y,
             BufRO<float4> params,
             uint width, uint height, uint src_width, uint src_height,
             uint mode, uint packed, uint border_bits, ThreadId id) {
    if (id.x >= width || id.y >= height) { return; }
    uint interpolation = packed & 0xffu;
    uint border = (packed >> 8) & 0xffu;
    float border_value = asfloat(border_bits);
    float2 p;
    if (mode == 2u) {
        p = float2(map_x.Load(int3(int2(id.xy), 0)).r,
                   map_y.Load(int3(int2(id.xy), 0)).r);
    } else {
        // Explicit FMA in the reference's nesting order, not
        // dot(): contraction of a dot product is backend-defined,
        // and a source coordinate landing exactly on the border
        // gate or a nearest half-pixel flips on that ulp (affine
        // ty = -2.0 mapped dst (12, 0) to y = -6e-8 under FMA
        // but y = 0 under mul+add). FMA makes the coordinate
        // backend-independent and identical to the CPU reference.
        float3 row0 = params[0].xyz;
        float3 row1 = params[1].xyz;
        float2 xy = float2(id.xy);
        p = float2(fma(row0.x, xy.x, fma(row0.y, xy.y, row0.z)),
                   fma(row1.x, xy.x, fma(row1.y, xy.y, row1.z)));
        if (mode == 1u) {
            float3 row2 = params[2].xyz;
            float w = fma(row2.x, xy.x, fma(row2.y, xy.y, row2.z));
            p = p / w;
        }
    }
    dst[id.xy] = sample_at(src, p, uint2(src_width, src_height),
                           interpolation, border, border_value);
}
