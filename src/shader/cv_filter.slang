import ngpu_std;

// Computer-vision spatial filters (slice 4): separable
// convolution (the box and Gaussian blurs are host-built tap
// sets through it), bilateral filter, median blur, and
// morphological dilate/erode over gray (R32Float) images.
//
// Algorithms follow kornia-imgproc: separable_filter applies
// the horizontal taps then the vertical taps with anchor
// len/2 per axis; the box kernel is uniform 1/(2r+1) and the
// Gaussian kernel is exp(-x^2 / (2 sigma^2)) normalized, both
// from filter::kernels; the bilateral weight is the product of
// the spatial and range Gaussians; median_blur takes the
// middle value of the 3x3 or 5x5 window; dilate/erode take the
// maximum/minimum over a box, cross, or ellipse structuring
// element (the ellipse row half-length is
// round(r * sqrt(1 - (dy/r)^2)), halves to even, as in
// morphology::ellipse_kernel). Border handling is the caller's
// choice per tap: constant value, replicate edge, or
// reflect-101 (kornia's PaddingMode set, minus reflect/wrap).
// Adapted from kornia-rs (https://github.com/kornia/kornia-rs),
// licensed under the Apache License, Version 2.0, rewritten in
// Slang compute for ephekta's texture types.
//
// Modes: 0 separable axis pass (taps buffer, one float4 per
// tap, extent = tap count, packed bit 16 = vertical),
// 1 bilateral (extent = radius, params = sigma_color /
// sigma_space bits), 2 median (extent = kernel size 3 or 5),
// 3 morphology (extent = radius, packed bits 16.. = shape
// 0 box / 1 cross / 2 ellipse, bit 24 = erode). The packed low
// byte is the border mode (0 constant, 1 replicate,
// 2 reflect-101).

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

float separable_at(Interpolated<float4> src, int2 p, uint2 size,
                   BufRO<float4> taps, uint count, bool vertical,
                   uint border, float border_value) {
    int anchor = int(count / 2u);
    float sum = 0.0;
    for (uint i = 0u; i < count; i++) {
        int offset = int(i) - anchor;
        int2 tap = vertical ? p + int2(0, offset)
                            : p + int2(offset, 0);
        sum += taps[i].x
             * load_border(src, tap, size, border, border_value);
    }
    return sum;
}

float bilateral_at(Interpolated<float4> src, int2 p, uint2 size,
                   int radius, float sigma_color, float sigma_space,
                   uint border, float border_value) {
    float center = src.Load(int3(p, 0)).r;
    float inv_color = 1.0 / (2.0 * sigma_color * sigma_color);
    float inv_space = 1.0 / (2.0 * sigma_space * sigma_space);
    float sum = 0.0;
    float weight_sum = 0.0;
    for (int dy = -radius; dy <= radius; dy++) {
        for (int dx = -radius; dx <= radius; dx++) {
            float v = load_border(src, p + int2(dx, dy), size,
                                  border, border_value);
            float diff = v - center;
            float dist2 = float(dx * dx + dy * dy);
            float w = exp(-dist2 * inv_space
                          - diff * diff * inv_color);
            sum += w * v;
            weight_sum += w;
        }
    }
    return sum / weight_sum;
}

float median_at(Interpolated<float4> src, int2 p, uint2 size,
                int radius, uint border, float border_value) {
    // Insertion sort of at most 25 taps; the middle element is
    // the median. NaN taps sort as greater than every value
    // (total order), matching the CPU reference.
    float values[25];
    uint count = 0u;
    for (int dy = -radius; dy <= radius; dy++) {
        for (int dx = -radius; dx <= radius; dx++) {
            float v = load_border(src, p + int2(dx, dy), size,
                                  border, border_value);
            uint slot = count;
            while (slot > 0u
                   && (values[slot - 1u] > v
                       || (isnan(values[slot - 1u]) && !isnan(v)))) {
                values[slot] = values[slot - 1u];
                slot--;
            }
            values[slot] = v;
            count++;
        }
    }
    return values[count / 2u];
}

bool in_element(int2 offset, int radius, uint shape) {
    if (shape == 0u) { return true; }
    if (shape == 1u) { return offset.x == 0 || offset.y == 0; }
    if (radius == 0) { return true; }
    float r = float(radius);
    float dy = float(offset.y);
    float half = r * sqrt(max(0.0, 1.0 - dy * dy / (r * r)));
    // Round halves to even, as kornia's ellipse_kernel does.
    float floored = floor(half);
    float frac = half - floored;
    float rounded = frac > 0.5 ? floored + 1.0
        : frac < 0.5 ? floored
        : (floored % 2.0 == 0.0 ? floored : floored + 1.0);
    return abs(float(offset.x)) <= rounded;
}

float morphology_at(Interpolated<float4> src, int2 p, uint2 size,
                    int radius, uint shape, bool erode,
                    uint border, float border_value) {
    float best = erode ? 1.0 / 0.0 : -1.0 / 0.0;
    for (int dy = -radius; dy <= radius; dy++) {
        for (int dx = -radius; dx <= radius; dx++) {
            if (!in_element(int2(dx, dy), radius, shape)) {
                continue;
            }
            float v = load_border(src, p + int2(dx, dy), size,
                                  border, border_value);
            best = erode ? min(best, v) : max(best, v);
        }
    }
    return best;
}

[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_main(DirectSpatial<float> dst, Interpolated<float4> src,
             BufRO<float4> taps,
             uint width, uint height, uint mode, uint packed,
             uint param0_bits, uint param1_bits, uint border_bits,
             uint extent, ThreadId id) {
    if (id.x >= width || id.y >= height) { return; }
    uint border = packed & 0xffu;
    float border_value = asfloat(border_bits);
    uint2 size = uint2(width, height);
    int2 p = int2(id.xy);
    float result;
    if (mode == 0u) {
        result = separable_at(src, p, size, taps, extent,
                              (packed & 0x10000u) != 0u,
                              border, border_value);
    } else if (mode == 1u) {
        result = bilateral_at(src, p, size, int(extent),
                              asfloat(param0_bits),
                              asfloat(param1_bits),
                              border, border_value);
    } else if (mode == 2u) {
        result = median_at(src, p, size, int(extent / 2u),
                           border, border_value);
    } else {
        result = morphology_at(src, p, size, int(extent),
                               (packed >> 16) & 0xffu,
                               (packed & 0x1000000u) != 0u,
                               border, border_value);
    }
    dst[id.xy] = result;
}
