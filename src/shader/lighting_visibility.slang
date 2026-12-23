// Concatenated after lighting_common.slang.

[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_visibility(DirectSpatial<float4> vis, Scattered<float4> quads,
                   uint width, uint height, uint quad_count, ThreadId id) {
    if (id.x >= width || id.y >= height) { return; }
    float2 pos = float2(float(id.x) + 0.5, float(id.y) + 0.5);
    float best_depth = 1e30;
    float best_id = 0.0;
    float best_coverage = 0.0;
    float3 best_normal = float3(0.0, 0.0, -1.0);
    for (uint i = 0u; i < quad_count; i++) {
        float3 center = quad_center(quads, i);
        if (center.z >= best_depth) { continue; }
        float2 p = pos - center.xy;
        float rot = -quad_rotation(quads, i);
        float c = cos(rot);
        float s = sin(rot);
        float2 local = float2(c * p.x - s * p.y, s * p.x + c * p.y);
        float2 half_size = quad_half(quads, i);
        float2 d = abs(local) - half_size;
        float dist = length(max(d, float2(0.0, 0.0)))
            + min(max(d.x, d.y), 0.0);
        float coverage = clamp(0.5 - dist, 0.0, 1.0) * quad_opacity(quads, i);
        if (coverage <= 0.0) { continue; }
        best_depth = center.z;
        best_id = float(i + 1u);
        best_coverage = min(coverage, 0.999);
        best_normal = quad_normal(quads, i);
    }
    vis[id.xy] = float4(best_id + best_coverage, best_depth,
                        best_normal.x, best_normal.y);
}

