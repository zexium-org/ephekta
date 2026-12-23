
// Ray-query shade entry point. Concatenated after lighting_common.slang.
// Only compiled when the adapter reports RAY_QUERY and the caller
// opted in (ShadowMode::RayQuery); see lighting.rs module docs.

float rt_shadow(Accel scene, Scattered<float4> lights, uint light_index,
                float3 point, float3 normal, uint samples) {
    float3 to_light;
    float dist;
    float radius;
    light_vector(lights, light_index, point, to_light, dist, radius);
    uint taps = clamp(samples, 1u, 64u);
    uint visible = 0u;
    for (uint tap = 0u; tap < taps; tap++) {
        float2 offset = disc_offset(tap, taps, radius);
        RayDesc ray;
        ray.Origin = point + normal * 0.05;
        ray.TMin = 0.01;
        ray.Direction = normalize(to_light + float3(offset * 0.01, 0.0));
        ray.TMax = min(dist, 1e30);
        RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
        q.TraceRayInline(scene, RAY_FLAG_FORCE_OPAQUE, 0xFF, ray);
        q.Proceed();
        if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
            visible++;
        }
    }
    return float(visible) / float(taps);
}

[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_shade_rt(Accel scene, DirectSpatial<float4> dst,
                 Interpolated<float4> vis, Interpolated<float4> working,
                 Scattered<float4> quads, Scattered<float4> lights,
                 Scattered<float4> params,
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
            ? rt_shadow(scene, lights, i, point, normal, samples)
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
