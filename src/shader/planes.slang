import ngpu_std;

// Ray-traced compositing of depth planes. Each plane is a frame-sized
// premultiplied image lying on
// z = depth + slope . (pixel - frame center); smaller z is nearer.
// Plane = 4 float4 lanes, light = 3 (as lighting.rs packs them):
//   0: depth, slope.x, slope.y, blend
//   1: velocity matrix (row major 2x2)
//   2: velocity offset.xy, emissive, reflectivity
//   3: image slot
// params: [width, height, plane_count, light_count],
//         [unused, shadow_samples, emissive_samples, lit],
//         [ambient.rgb, far]

static const uint MAX_PLANES = 128u;
static const float EMPTY = 1e30;

struct Scene {
    BufRO<float4> planes;
    BufRO<float4> lights;
    uint2 size;
    uint count;
};

float plane_depth(Scene scene, uint i, float2 pixel) {
    float4 lane = scene.planes[i * 4u];
    return lane.x + dot(lane.yz, pixel - float2(scene.size) * 0.5);
}

float4 texel_at(Scene scene, uint i, int2 p) {
    if (any(p < int2(0, 0)) || any(p >= int2(scene.size))) { return float4(0.0); }
    uint slot = uint(scene.planes[i * 4u + 3u].x);
    Texture2D<float4> image = ngpu_interpolated<float4>(NonUniformResourceIndex(slot));
    return image.Load(int3(p, 0));
}

// Distance along `dir` from `point` to plane `i`; negative when missed.
float hit_distance(Scene scene, uint i, float3 point, float3 dir) {
    float2 slope = scene.planes[i * 4u].yz;
    float denominator = dir.z - dot(slope, dir.xy);
    if (abs(denominator) < 1e-6) { return -1.0; }
    return (plane_depth(scene, i, point.xy) - point.z) / denominator;
}

float transmittance(Scene scene, uint self_index, float3 point, float3 dir,
                    float max_dist) {
    float visible = 1.0;
    for (uint i = 0u; i < scene.count; i++) {
        if (i == self_index) { continue; }
        float t = hit_distance(scene, i, point, dir);
        if (t <= 0.5 || t >= max_dist) { continue; }
        visible *= 1.0 - texel_at(scene, i, int2(point.xy + dir.xy * t)).a;
    }
    return visible;
}

// Color seen along a ray, front to back.
float3 trace(Scene scene, uint self_index, float3 point, float3 dir,
             float3 miss) {
    float3 color = float3(0.0);
    float visible = 1.0;
    float last = 0.5;
    for (uint step = 0u; step < scene.count; step++) {
        float best = EMPTY;
        uint hit = 0u;
        for (uint i = 0u; i < scene.count; i++) {
            if (i == self_index) { continue; }
            float t = hit_distance(scene, i, point, dir);
            if (t > last && t < best) {
                best = t;
                hit = i;
            }
        }
        if (best >= EMPTY) { break; }
        float4 texel = texel_at(scene, hit, int2(point.xy + dir.xy * best));
        color += texel.rgb * visible;
        visible *= 1.0 - texel.a;
        last = best;
    }
    return color + miss * visible;
}

float3 direct_light(Scene scene, uint self_index, float3 point, float3 normal,
                    uint light_count, uint samples) {
    float3 sum = float3(0.0);
    for (uint i = 0u; i < light_count; i++) {
        float4 vector = scene.lights[i * 3u];
        float4 color = scene.lights[i * 3u + 1u];
        float radius = scene.lights[i * 3u + 2u].x;
        float3 to_light = -normalize(vector.xyz);
        float dist = EMPTY;
        if (vector.w >= 0.5) {
            float3 delta = vector.xyz - point;
            dist = max(length(delta), 1e-6);
            to_light = delta / dist;
        }
        // Planes are thin sheets, lit from either side.
        float facing = abs(dot(normal, to_light));
        if (facing <= 0.0 || color.w <= 0.0) { continue; }
        float3 side = abs(to_light.y) < 0.9
            ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        float3 right = normalize(cross(to_light, side));
        float3 up = cross(right, to_light);
        uint taps = radius > 0.0 ? samples : 1u;
        float visible = 0.0;
        for (uint tap = 0u; tap < taps; tap++) {
            float r = taps > 1u ? radius * sqrt((float(tap) + 0.5) / float(taps)) : 0.0;
            float theta = float(tap) * 2.399963;
            float3 offset = (right * cos(theta) + up * sin(theta)) * r;
            float3 dir = vector.w >= 0.5
                ? normalize(vector.xyz + offset - point)
                : normalize(to_light + offset * 0.001);
            visible += transmittance(scene, self_index, point, dir, dist);
        }
        sum += color.rgb * color.w * facing * visible / float(taps);
    }
    return sum;
}

// Light arriving from emissive planes, sampled over their images.
float3 emitted_light(Scene scene, uint self_index, float3 point, float3 normal,
                     uint samples) {
    float3 sum = float3(0.0);
    for (uint i = 0u; i < scene.count; i++) {
        float emissive = scene.planes[i * 4u + 2u].z;
        if (i == self_index || emissive <= 0.0) { continue; }
        float area = float(scene.size.x) * float(scene.size.y) / float(samples);
        for (uint s = 0u; s < samples; s++) {
            float2 cell = float2(frac((float(s) + 0.5) * 0.754877666),
                                 frac((float(s) + 0.5) * 0.569840291));
            float2 pixel = cell * float2(scene.size);
            float4 texel = texel_at(scene, i, int2(pixel));
            if (texel.a <= 0.0) { continue; }
            float3 delta = float3(pixel, plane_depth(scene, i, pixel)) - point;
            float dist = max(length(delta), 1.0);
            float3 dir = delta / dist;
            float facing = abs(dot(normal, dir));
            float form = area * facing * abs(dir.z) / (3.14159265 * dist * dist + area);
            if (form <= 1e-5) { continue; }
            float visible = transmittance(scene, self_index, point, dir, dist - 0.5);
            sum += texel.rgb * emissive * form * visible;
        }
    }
    return sum;
}

float blend_channel(float d, float s, uint blend) {
    if (blend == 1u) { return d + s; }
    if (blend == 2u) { return 1.0 - (1.0 - d) * (1.0 - s); }
    if (blend == 3u) { return d * s; }
    if (blend == 4u) { return d <= 0.5 ? 2.0 * d * s : 1.0 - 2.0 * (1.0 - d) * (1.0 - s); }
    if (blend == 5u) { return max(d, s); }
    if (blend == 6u) { return min(d, s); }
    if (blend == 9u) { return abs(d - s); }
    if (blend == 10u) { return d + s - 2.0 * d * s; }
    return s;
}

[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_main(DirectSpatial<float4> color_out, DirectSpatial<float4> depth_out,
             DirectSpatial<float4> velocity_out, BufRO<float4> planes, BufRO<float4> lights, BufRO<float4> params,
             ThreadId id) {
    uint2 size = uint2(params[0].xy);
    if (id.x >= size.x || id.y >= size.y) { return; }
    Scene scene = { planes, lights, size, min(uint(params[0].z), MAX_PLANES) };
    uint light_count = uint(params[0].w);
    uint shadow_samples = uint(params[1].y);
    uint emissive_samples = uint(params[1].z);
    bool lit = params[1].w > 0.5;
    float3 ambient = params[2].rgb;
    float2 pixel = float2(id.xy) + 0.5;

    // Back to front; equal depths keep submission order.
    uint order[MAX_PLANES];
    float depths[MAX_PLANES];
    uint used = 0u;
    for (uint i = 0u; i < scene.count; i++) {
        float4 texel = texel_at(scene, i, int2(id.xy));
        if (texel.a <= 0.0 && all(texel.rgb <= float3(0.0))) { continue; }
        float z = plane_depth(scene, i, pixel);
        uint at = used;
        while (at > 0u && depths[at - 1u] < z) {
            order[at] = order[at - 1u];
            depths[at] = depths[at - 1u];
            at--;
        }
        order[at] = i;
        depths[at] = z;
        used++;
    }

    float3 rgb = float3(0.0);
    float alpha = 0.0;
    float depth = params[2].w;
    float2 velocity = float2(0.0);
    for (uint n = 0u; n < used; n++) {
        uint i = order[n];
        float4 texel = texel_at(scene, i, int2(id.xy));
        float a = clamp(texel.a, 0.0, 1.0);
        float3 source = a > 0.0 ? texel.rgb / a : texel.rgb;
        float4 surface = planes[i * 4u + 2u];
        if (lit) {
            float3 point = float3(pixel, depths[n]);
            float3 normal = normalize(float3(planes[i * 4u].yz, -1.0));
            float3 light = ambient
                + direct_light(scene, i, point, normal, light_count, shadow_samples)
                + emitted_light(scene, i, point, normal, emissive_samples);
            source *= light + surface.z;
            if (surface.w > 0.0) {
                float3 bounce = reflect(float3(0.0, 0.0, 1.0), normal);
                source = lerp(source, trace(scene, i, point, bounce, ambient),
                              clamp(surface.w, 0.0, 1.0));
            }
        }
        uint blend = uint(planes[i * 4u].w);
        float3 under = alpha > 0.0 ? rgb / alpha : float3(0.0);
        float3 mixed = float3(blend_channel(under.r, source.r, blend),
                              blend_channel(under.g, source.g, blend),
                              blend_channel(under.b, source.b, blend));
        float3 blended = lerp(source, mixed, alpha);
        rgb = blended * a + rgb * (1.0 - a);
        alpha = a + alpha * (1.0 - a);
        if (a > 0.5) {
            float4 matrix = planes[i * 4u + 1u];
            velocity = float2(dot(matrix.xy, pixel), dot(matrix.zw, pixel)) + surface.xy;
            depth = depths[n];
        }
    }
    color_out[id.xy] = float4(rgb, alpha);
    depth_out[id.xy] = float4(depth, 0.0, 0.0, 1.0);
    velocity_out[id.xy] = float4(velocity, 0.0, 1.0);
}
