import ngpu_std;

// Lighting (Phase 5) shared code. Quad = 6 float4 lanes, light = 3.
// Visibility texture: [id + 1 + coverage_frac, depth, normal.x, normal.y]
// (id 0 = background; normal.z reconstructed, facing camera).

float3 quad_center(Scattered<float4> quads, uint i) { return quads[i * 6u].xyz; }
float quad_opacity(Scattered<float4> quads, uint i) { return quads[i * 6u].w; }
float2 quad_half(Scattered<float4> quads, uint i) { return quads[i * 6u + 1u].xy; }
float quad_rotation(Scattered<float4> quads, uint i) { return quads[i * 6u + 1u].z; }
float quad_roughness(Scattered<float4> quads, uint i) { return quads[i * 6u + 1u].w; }
float3 quad_albedo(Scattered<float4> quads, uint i) { return quads[i * 6u + 2u].rgb; }
float quad_metalness(Scattered<float4> quads, uint i) { return quads[i * 6u + 2u].w; }
float3 quad_emissive(Scattered<float4> quads, uint i) { return quads[i * 6u + 3u].rgb; }
float quad_transmission(Scattered<float4> quads, uint i) { return quads[i * 6u + 3u].w; }
float3 quad_normal(Scattered<float4> quads, uint i) {
    float3 n = quads[i * 6u + 4u].xyz;
    return dot(n, n) > 1e-8 ? normalize(n) : float3(0.0, 0.0, -1.0);
}
float quad_ior(Scattered<float4> quads, uint i) { return quads[i * 6u + 4u].w; }

float2 disc_offset(uint tap, uint taps, float radius) {
    if (taps <= 1u || radius <= 0.0) { return float2(0.0, 0.0); }
    float frac = (float(tap) + 0.5) / float(taps);
    float r = radius * sqrt(frac);
    float theta = float(tap) * 2.399963;
    return float2(r * cos(theta), r * sin(theta));
}

// Direction toward the light, distance to it, emitter radius.
void light_vector(Scattered<float4> lights, uint i, float3 point,
                  out float3 to_light, out float dist, out float radius) {
    float4 v = lights[i * 3u];
    radius = lights[i * 3u + 2u].x;
    if (v.w < 0.5) {
        to_light = -normalize(v.xyz);
        dist = 1e30;
    } else {
        float3 delta = v.xyz - point;
        dist = max(length(delta), 1e-6);
        to_light = delta / dist;
    }
}

bool analytic_occluded(Scattered<float4> quads, uint quad_count, uint self_index,
                       float3 point, float3 dir, float max_dist) {
    for (uint i = 0u; i < quad_count; i++) {
        if (i == self_index || quad_opacity(quads, i) <= 0.0) { continue; }
        if (abs(dir.z) < 1e-6) { continue; }
        float3 center = quad_center(quads, i);
        float t = (center.z - point.z) / dir.z;
        if (t <= 0.01 || t >= max_dist) { continue; }
        float2 hit = point.xy + dir.xy * t - center.xy;
        float rot = -quad_rotation(quads, i);
        float c = cos(rot);
        float s = sin(rot);
        float2 local = float2(c * hit.x - s * hit.y, s * hit.x + c * hit.y);
        float2 half_size = quad_half(quads, i);
        if (abs(local.x) <= half_size.x && abs(local.y) <= half_size.y) {
            return true;
        }
    }
    return false;
}

float analytic_shadow(Scattered<float4> quads, uint quad_count, uint self_index,
                      Scattered<float4> lights, uint light_index,
                      float3 point, uint samples) {
    float3 to_light;
    float dist;
    float radius;
    light_vector(lights, light_index, point, to_light, dist, radius);
    uint taps = clamp(samples, 1u, 64u);
    uint visible = 0u;
    for (uint tap = 0u; tap < taps; tap++) {
        float2 offset = disc_offset(tap, taps, radius);
        float3 dir = normalize(to_light + float3(offset * 0.01, 0.0));
        if (!analytic_occluded(quads, quad_count, self_index, point, dir, dist)) {
            visible++;
        }
    }
    return float(visible) / float(taps);
}

float3 shade_pixel(Scattered<float4> quads, uint quad_index,
                   uint quad_count,
                   Scattered<float4> lights, uint light_count,
                   float shadow[8], float3 point, float3 normal,
                   float3 background, float3 ambient, float3 environment,
                   float gi_strength,
                   float2 pixel, uint2 size) {
    float3 albedo = quad_albedo(quads, quad_index);
    float metalness = quad_metalness(quads, quad_index);
    float roughness = quad_roughness(quads, quad_index);
    float3 view = float3(0.0, 0.0, -1.0);
    float ndv = clamp(dot(normal, -view), 0.0, 1.0);
    float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metalness);
    float3 fresnel = f0 + (1.0 - f0) * pow(1.0 - ndv, 5.0);

    float3 color = quad_emissive(quads, quad_index)
        + albedo * ambient * (1.0 - metalness);
    for (uint i = 0u; i < light_count && i < 8u; i++) {
        float3 to_light;
        float dist;
        float radius;
        light_vector(lights, i, point, to_light, dist, radius);
        float4 lc = lights[i * 3u + 1u];
        float attenuation = lights[i * 3u].w < 0.5
            ? 1.0
            : 1.0 / (1.0 + dist * dist * 0.0001);
        float ndl = clamp(dot(normal, to_light), 0.0, 1.0);
        float3 half_vec = normalize(to_light - view);
        float ndh = clamp(dot(normal, half_vec), 0.0, 1.0);
        float shininess = exp2(10.0 * (1.0 - roughness) + 1.0);
        float specular = pow(ndh, shininess) * (1.0 - roughness);
        float3 diffuse = albedo * (1.0 - metalness) * ndl;
        color += (diffuse + fresnel * specular) * lc.rgb * lc.w
            * attenuation * shadow[i];
    }
    // Hybrid GI: emissive quads as area lights (form factor +
    // analytic occlusion toward the emitter center). Mirrors
    // lighting::reference_gi.
    if (gi_strength > 0.0) {
        float3 gi = float3(0.0);
        for (uint j = 0u; j < quad_count; j++) {
            if (j == quad_index || quad_opacity(quads, j) <= 0.0) { continue; }
            float3 emissive = quad_emissive(quads, j);
            if (emissive.r <= 0.0 && emissive.g <= 0.0 && emissive.b <= 0.0) {
                continue;
            }
            float3 delta = quad_center(quads, j) - point;
            float dist = max(length(delta), 1e-6);
            float3 dir = delta / dist;
            float cos_receiver = clamp(dot(normal, dir), 0.0, 1.0);
            float cos_emitter = clamp(dot(quad_normal(quads, j), -dir), 0.0, 1.0);
            if (cos_receiver <= 0.0 || cos_emitter <= 0.0) { continue; }
            if (analytic_occluded(quads, quad_count, quad_index, point, dir,
                                  dist * 0.99)) {
                continue;
            }
            float2 half_size = quad_half(quads, j);
            float area = 4.0 * half_size.x * half_size.y;
            float form = area * cos_receiver * cos_emitter
                / (dist * dist + area);
            gi += emissive * form;
        }
        color += albedo * (1.0 - metalness) * gi * gi_strength;
    }
    // Reflection: environment tinted by fresnel, blurred toward the
    // background color as roughness grows (no env texture in Phase 5).
    float3 reflected = lerp(environment, background, roughness * 0.5);
    color += reflected * fresnel * (0.25 + 0.75 * metalness);
    // Refraction: background seen through the surface, offset by the
    // normal and ior (screen-space approximation).
    float transmission = quad_transmission(quads, quad_index);
    if (transmission > 0.0) {
        float bend = (quad_ior(quads, quad_index) - 1.0) * 24.0;
        float2 shifted = pixel + normal.xy * bend;
        float vignette = clamp(1.0 - length(shifted / float2(size) - 0.5), 0.0, 1.0);
        color = lerp(color, background * vignette + color * 0.25, transmission);
    }
    return color;
}

float4 load_clamp_tex(Interpolated<float4> tex, int2 p, uint2 size) {
    int2 c = clamp(p, int2(0, 0), int2(size) - 1);
    return tex.Load(int3(c, 0));
}
