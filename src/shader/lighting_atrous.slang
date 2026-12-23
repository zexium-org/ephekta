// Concatenated after lighting_common.slang.

[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_atrous(DirectSpatial<float4> dst, Interpolated<float4> src,
               Interpolated<float4> vis,
               uint width, uint height, uint step, ThreadId id) {
    if (id.x >= width || id.y >= height) { return; }
    uint2 size = uint2(width, height);
    float4 center = load_clamp_tex(src, int2(id.xy), size);
    float4 v = load_clamp_tex(vis, int2(id.xy), size);
    float4 sum = center;
    float weight_sum = 1.0;
    // 5x5 B3-spline kernel, edge-aware on visibility id/depth.
    float kernel[5] = { 1.0 / 16.0, 1.0 / 4.0, 3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0 };
    for (int dy = -2; dy <= 2; dy++) {
        for (int dx = -2; dx <= 2; dx++) {
            if (dx == 0 && dy == 0) { continue; }
            int2 p = int2(id.xy) + int2(dx, dy) * int(step);
            float4 sample = load_clamp_tex(src, p, size);
            float4 sv = load_clamp_tex(vis, p, size);
            float edge = (floor(sv.x) == floor(v.x))
                ? exp(-abs(sv.y - v.y) * 0.1)
                : 0.0;
            float w = kernel[dx + 2] * kernel[dy + 2] * edge * 16.0;
            sum += sample * w;
            weight_sum += w;
        }
    }
    dst[id.xy] = sum / weight_sum;
}
