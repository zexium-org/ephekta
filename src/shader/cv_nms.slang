import ngpu_std;

// Computer-vision non-maximum suppression (slice 2): every pixel
// whose response exceeds the threshold and is the strict maximum
// of its (2*radius+1)^2 neighbourhood appends one point
// (x, y, response, 0) to the point buffer through an atomic
// counter. Ties on a plateau resolve to the lowest raster index,
// so a flat maximum yields exactly one point. Out-of-image
// neighbours do not suppress a border pixel; response maps from
// the FAST/Harris kernels are already zero at their borders.
//
// The CPU reads back only the counter and the appended points,
// never the response image, then sorts by response for top-k
// selection. If the counter exceeds capacity the host reports
// the overflow instead of silently returning a partial set.
//
// The suppression rule (threshold + neighbourhood maximum, the
// dilate-and-compare of kornia-imgproc's good-features path) is
// adapted from kornia-rs (https://github.com/kornia/kornia-rs),
// licensed under the Apache License, Version 2.0, rewritten in
// Slang compute for ephekta's texture types.

[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_main(Interpolated<float4> src, Scattered<float4> points,
             Scattered<Interlocked<uint>> counter,
             uint width, uint height, uint threshold_bits,
             uint radius, uint capacity, ThreadId id) {
    if (id.x >= width || id.y >= height) { return; }
    float response = src.Load(int3(int2(id.xy), 0)).r;
    if (!(response > asfloat(threshold_bits))) { return; }
    uint index = id.y * width + id.x;
    int r = int(radius);
    for (int dy = -r; dy <= r; dy++) {
        for (int dx = -r; dx <= r; dx++) {
            if (dx == 0 && dy == 0) { continue; }
            int2 p = int2(id.xy) + int2(dx, dy);
            if (p.x < 0 || p.y < 0 || p.x >= int(width)
                || p.y >= int(height)) {
                continue;
            }
            float other = src.Load(int3(p, 0)).r;
            uint other_index = uint(p.y) * width + uint(p.x);
            if (other > response
                || (other == response && other_index < index)) {
                return;
            }
        }
    }
    uint slot = InterlockedAdd(counter[0], 1u);
    if (slot < capacity) {
        points[slot] = float4(float(id.x), float(id.y), response, 0.0);
    }
}
