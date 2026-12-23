import ngpu_std;

// Instance layout: 5 float4 lanes per instance.
// 0: center.xy, half_size.xy   1: color rgba
// 2: rotation, depth, kind, param   3: uv_rect   4: outline rgb, width
// kind: 0=rounded rect 1=ellipse 2=ring 3=capsule 4=glyph SDF

static const uint TILE = 16u;

float instance_radius(Scattered<float4> instances, uint i) {
    float2 half_size = instances[i * 5u].zw;
    float outline = instances[i * 5u + 4u].w;
    return length(half_size) + outline + 2.0;
}

void tile_range(Scattered<float4> instances, uint i, uint width, uint height,
                out int2 lo, out int2 hi) {
    float2 center = instances[i * 5u].xy;
    float r = instance_radius(instances, i);
    lo = clamp(int2(floor((center - r) / float(TILE))), int2(0, 0),
               int2(int(width / TILE), int(height / TILE)));
    hi = clamp(int2(floor((center + r) / float(TILE))), int2(0, 0),
               int2(int(width / TILE), int(height / TILE)));
}
