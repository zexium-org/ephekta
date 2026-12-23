// Concatenated after lighting_common.slang.

[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_shade(DirectSpatial<float4> dst, Interpolated<float4> vis,
              Interpolated<float4> working, Scattered<float4> quads,
              Scattered<float4> lights, Scattered<float4> params,
              uint width, uint height, uint quad_count, uint light_count,
              uint samples, ThreadId id) {
    if (id.x >= width || id.y >= height) { return; }
    uint2 size = uint2(width, height);
    float4 background = load_clamp_tex(working, int2(id.xy), size);
    float4 v = load_clamp_tex(vis, int2(id.xy), size);
    uint quad_index = uint(floor(v.x));
    if (quad_index == 0u) {
        dst[id.xy] = background;
        return;
    }
    quad_index -= 1u;
    float coverage = frac(v.x);
    float3 point = float3(float(id.x) + 0.5, float(id.y) + 0.5, v.y);
    float nz = -sqrt(max(1.0 - v.z * v.z - v.w * v.w, 0.0));
    float3 normal = normalize(float3(v.z, v.w, nz));
    float shadow[8];
    for (uint i = 0u; i < 8u; i++) {
        shadow[i] = i < light_count
            ? analytic_shadow(quads, quad_count, quad_index, lights, i, point, samples)
            : 1.0;
    }
    float3 lit = shade_pixel(quads, quad_index, quad_count,
                             lights, light_count, shadow,
                             point, normal, background.rgb,
                             params[0].rgb, params[1].rgb, params[2].x,
                             float2(id.xy), size);
    dst[id.xy] = float4(lerp(background.rgb, lit, coverage),
                        max(background.a, coverage));
}

