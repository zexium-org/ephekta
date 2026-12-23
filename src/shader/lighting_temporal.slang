// Concatenated after lighting_common.slang.

[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_temporal(DirectSpatial<float4> dst, Interpolated<float4> current,
                 Interpolated<float4> history, Interpolated<float4> vis,
                 Interpolated<float4> history_vis,
                 uint width, uint height, uint alpha_bits, ThreadId id) {
    if (id.x >= width || id.y >= height) { return; }
    uint2 size = uint2(width, height);
    float4 cur = load_clamp_tex(current, int2(id.xy), size);
    float4 hist = load_clamp_tex(history, int2(id.xy), size);
    float4 v = load_clamp_tex(vis, int2(id.xy), size);
    float4 hv = load_clamp_tex(history_vis, int2(id.xy), size);
    float alpha = asfloat(alpha_bits);
    bool reuse = floor(v.x) == floor(hv.x) && abs(v.y - hv.y) < 0.5;
    dst[id.xy] = reuse ? lerp(hist, cur, alpha) : cur;
}

