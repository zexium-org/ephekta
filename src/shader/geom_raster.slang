// SDF rasterization into weighted-blended OIT accum + revealage.

float sd_rounded_rect(float2 p, float2 half_size, float radius) {
    float2 q = abs(p) - half_size + radius;
    return length(max(q, float2(0.0, 0.0))) + min(max(q.x, q.y), 0.0) - radius;
}

float sd_ellipse(float2 p, float2 half_size) {
    // Approximate ellipse SDF (iq).
    float2 pa = abs(p);
    float2 ab = half_size;
    float2 p_ab = pa / ab;
    float k0 = length(p_ab);
    float k1 = length(p_ab / ab);
    return k1 > 1e-6 ? k0 * (k0 - 1.0) / k1 : -min(ab.x, ab.y);
}

float sd_capsule(float2 p, float2 half_size) {
    float2 a = float2(-half_size.x, 0.0);
    float2 b = float2(half_size.x, 0.0);
    float2 pa = p - a;
    float2 ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h) - half_size.y;
}

[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_main(DirectSpatial<float4> accum, DirectSpatial<float4> reveal,
             Scattered<float4> instances,
             Scattered<Interlocked<uint>> tile_count, Scattered<uint> tile_start,
             Scattered<uint> tile_list, Interpolated<float4> atlas,
             uint width, uint height, uint capacity, uint atlas_width, uint atlas_height, ThreadId id) {
    if (id.x >= width || id.y >= height) { return; }
    uint tiles_x = width / TILE + 1u;
    uint tile = (id.y / TILE) * tiles_x + (id.x / TILE);
    uint start = min(tile_start[tile], capacity);
    uint len = min(InterlockedLoad(tile_count[tile]), capacity - start);
    float2 pos = float2(float(id.x) + 0.5, float(id.y) + 0.5);
    float4 acc = float4(0.0, 0.0, 0.0, 0.0);
    float revealage = 1.0;
    for (uint n = 0u; n < len; n++) {
        uint i = tile_list[start + n];
        float4 lane0 = instances[i * 5u];
        float4 color = instances[i * 5u + 1u];
        float4 misc = instances[i * 5u + 2u];
        float4 uv_rect = instances[i * 5u + 3u];
        float4 outline = instances[i * 5u + 4u];
        float2 p = pos - lane0.xy;
        float c = cos(-misc.x);
        float s = sin(-misc.x);
        p = float2(c * p.x - s * p.y, s * p.x + c * p.y);
        float2 half_size = lane0.zw;
        float dist;
        if (misc.z < 0.5) {
            dist = sd_rounded_rect(p, half_size, min(misc.w, min(half_size.x, half_size.y)));
        } else if (misc.z < 1.5) {
            dist = sd_ellipse(p, half_size);
        } else if (misc.z < 2.5) {
            dist = abs(sd_ellipse(p, half_size)) - misc.w * 0.5;
        } else if (misc.z < 3.5) {
            dist = sd_capsule(p, half_size);
        } else {
            float2 uv = lerp(uv_rect.xy, uv_rect.zw,
                             clamp(p / (half_size * 2.0) + 0.5, 0.0, 1.0));
            int2 atlas_size = int2(int(atlas_width), int(atlas_height));
            float d = atlas.Load(int3(int(uv.x * float(atlas_size.x)),
                                      int(uv.y * float(atlas_size.y)), 0)).r;
            // Convert normalized SDF to approximate pixels.
            dist = (misc.w - d) * min(half_size.x, half_size.y) * 2.0;
        }
        float aa = 1.0;
        float coverage = clamp(0.5 - dist / aa, 0.0, 1.0);
        float outline_cov = outline.w > 0.0
            ? clamp(0.5 - (dist - outline.w) / aa, 0.0, 1.0) - coverage
            : 0.0;
        float3 rgb = color.rgb;
        float alpha = color.a * coverage;
        if (outline_cov > 0.0) {
            rgb = lerp(rgb, outline.rgb, outline_cov / max(coverage + outline_cov, 1e-6));
            alpha = max(alpha, outline_cov);
        }
        if (alpha <= 0.001) { continue; }
        float z = misc.y * 10.0;
        float w = alpha * clamp(0.03 / (1e-5 + pow(z / 200.0, 4.0)
                                         + pow(z / 5.0, 2.0)), 0.01, 3000.0);
        acc += float4(rgb * alpha, alpha) * w;
        revealage *= 1.0 - alpha;
    }
    accum[id.xy] = acc;
    reveal[id.xy] = float4(revealage, 0.0, 0.0, 1.0);
}
