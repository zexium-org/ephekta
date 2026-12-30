import ngpu_std;

// Ray-traced compositing of depth planes. Each plane is a frame-sized
// premultiplied image lying on
// z = depth + slope . (pixel - frame center); smaller z is nearer.
// Plane = 5 float4 lanes, light = 3 (as lighting.rs packs them):
//   0: depth, slope.x, slope.y, blend
//   1: velocity matrix (row major 2x2)
//   2: velocity offset.xy, emissive, reflectivity
//   3: image slot, depth slot (negative on flat planes)
//   4: mesh image slot, vertex slot, node slot
// A plane with a depth slot is solid: its visible surface is that depth
// and rays hit its mesh (mesh.slang) instead of a flat sheet.
// params: [width, height, plane_count, light_count],
//         [unused, shadow_samples, emissive_samples, lit],
//         [ambient.rgb, far]

static const uint MAX_PLANES = 128u;
static const float EMPTY = 1e30;
static const uint SEGMENTS = 131072u;

struct Scene {
    BufRO<float4> planes;
    BufRO<float4> lights;
    uint2 size;
    uint count;
};

bool is_solid(Scene scene, uint i) { return scene.planes[i * 5u + 3u].y >= 0.0; }

Texture2D<float4> image_of(float slot) {
    return ngpu_interpolated<float4>(NonUniformResourceIndex(uint(slot)));
}

float plane_depth(Scene scene, uint i, float2 pixel) {
    if (is_solid(scene, i)) {
        int2 p = clamp(int2(pixel), int2(0), int2(scene.size) - 1);
        return image_of(scene.planes[i * 5u + 3u].y).Load(int3(p, 0)).r;
    }
    float4 lane = scene.planes[i * 5u];
    return lane.x + dot(lane.yz, pixel - float2(scene.size) * 0.5);
}

float4 texel_of(Scene scene, float slot, int2 p) {
    if (any(p < int2(0, 0)) || any(p >= int2(scene.size))) { return float4(0.0); }
    return image_of(slot).Load(int3(p, 0));
}

float4 texel_at(Scene scene, uint i, int2 p) {
    return texel_of(scene, scene.planes[i * 5u + 3u].x, p);
}

// Depth change per pixel of the surface seen at `pixel`.
float2 slope_at(Scene scene, uint i, float2 pixel) {
    if (!is_solid(scene, i)) { return scene.planes[i * 5u].yz; }
    float here = plane_depth(scene, i, pixel);
    float2 slope = float2(0.0);
    for (uint axis = 0u; axis < 2u; axis++) {
        float2 step = axis == 0u ? float2(1.0, 0.0) : float2(0.0, 1.0);
        bool ahead = texel_at(scene, i, int2(pixel + step)).a > 0.0;
        float2 other = ahead ? pixel + step : pixel - step;
        if (texel_at(scene, i, int2(other)).a > 0.0) {
            slope[axis] = (plane_depth(scene, i, other) - here) * (ahead ? 1.0 : -1.0);
        }
    }
    return slope;
}

struct Hit {
    float t;
    // Premultiplied.
    float4 color;
};

// Takes the surface at (t, image pixel) if something is there.
void take(Scene scene, uint i, float t, float2 pixel, float shade, float opacity,
          inout Hit hit) {
    float4 texel = texel_of(scene, scene.planes[i * 5u + 4u].x, int2(pixel));
    if (shade >= 0.0) {
        float3 base = texel.a > 0.0 ? texel.rgb / texel.a : texel.rgb;
        texel = float4(base * shade, 1.0) * opacity;
    }
    if (texel.a <= 0.0) { return; }
    hit.t = t;
    hit.color = texel;
}

StorageBuffer<float4> geometry_of(Scene scene, uint i) {
    return ngpu_scattered<float4>(
        NonUniformResourceIndex(uint(scene.planes[i * 5u + 4u].y)));
}

// Nearest point of a wall triangle inside (min_t, hit.t). Positions are
// homogeneous; a bounded leaf has all of them before the eye.
void hit_wall(Scene scene, uint i, float3 h[3], float2 pixel[3], float shade, float opacity,
              float3 point, float3 dir, float min_t, inout Hit hit) {
    float3 corner[3];
    for (uint k = 0u; k < 3u; k++) {
        corner[k] = float3(h[k].xy / h[k].z, h[k].z);
    }
    float3 edge1 = corner[1] - corner[0];
    float3 edge2 = corner[2] - corner[0];
    float3 p = cross(dir, edge2);
    float determinant = dot(edge1, p);
    if (abs(determinant) < 1e-9) { return; }
    float3 from = point - corner[0];
    float u = dot(from, p) / determinant;
    float3 q = cross(from, edge1);
    float v = dot(dir, q) / determinant;
    if (u < 0.0 || v < 0.0 || u + v > 1.0) { return; }
    float t = dot(edge2, q) / determinant;
    if (t <= min_t || t >= hit.t) { return; }
    take(scene, i, t, pixel[0] * (1.0 - u - v) + pixel[1] * u + pixel[2] * v,
         shade, opacity, hit);
}

// Both triangles of wall segment `segment`, see `mesh.slang`.
void hit_segment(Scene scene, uint i, uint segment, float3 point, float3 dir,
                 float min_t, inout Hit hit) {
    StorageBuffer<float4> geometry = geometry_of(scene, i);
    float4 header = geometry[0];
    uint record = 5u + segment * 3u;
    float4 a = geometry[record];
    float4 b = geometry[record + 1u];
    float4 c = geometry[record + 2u];
    float3 front[2] = { a.xyz + header.xyz, b.xyz + header.xyz };
    float2 first = float2(a.w, b.w);
    float3 lower[3] = { a.xyz, b.xyz, front[1] };
    float2 lower_pixel[3] = { first, c.xy, c.xy };
    hit_wall(scene, i, lower, lower_pixel, c.z, header.w, point, dir, min_t, hit);
    float3 upper[3] = { a.xyz, front[1], front[0] };
    float2 upper_pixel[3] = { first, c.xy, first };
    hit_wall(scene, i, upper, upper_pixel, c.z, header.w, point, dir, min_t, hit);
}

// A cap is a parallelogram in homogeneous coordinates, where the ray is a
// parabola: solving there stays exact under perspective.
void hit_cap(Scene scene, uint i, uint cap, float3 point, float3 dir,
             float min_t, inout Hit hit) {
    StorageBuffer<float4> geometry = geometry_of(scene, i);
    float3 back = geometry[1].xyz;
    float3 origin = back + (cap == 0u ? geometry[0].xyz : float3(0.0));
    float3 across = geometry[2].xyz - back;
    float3 down = geometry[4].xyz - back;
    float3 normal = cross(across, down);
    float3 h0 = float3(point.xy * point.z, point.z) - origin;
    float3 h1 = float3(point.xy * dir.z + dir.xy * point.z, dir.z);
    float3 h2 = float3(dir.xy * dir.z, 0.0);
    float a = dot(normal, h2);
    float b = dot(normal, h1);
    float c = dot(normal, h0);
    float roots[2] = { -1.0, -1.0 };
    float discriminant = b * b - 4.0 * a * c;
    if (discriminant >= 0.0) {
        // The form that keeps precision as `a` approaches zero.
        float q = -0.5 * (b + (b < 0.0 ? -1.0 : 1.0) * sqrt(discriminant));
        if (q != 0.0) { roots[0] = c / q; }
        if (a != 0.0) { roots[1] = q / a; }
    }
    float aa = dot(across, across);
    float ab = dot(across, down);
    float bb = dot(down, down);
    float area = aa * bb - ab * ab;
    for (uint r = 0u; r < 2u; r++) {
        float t = roots[r];
        if (t <= min_t || t >= hit.t || area <= 0.0 || point.z + dir.z * t <= 0.0) { continue; }
        float3 at = h0 + h1 * t + h2 * t * t;
        float u = (dot(at, across) * bb - dot(at, down) * ab) / area;
        float v = (dot(at, down) * aa - dot(at, across) * ab) / area;
        if (u < 0.0 || v < 0.0 || u > 1.0 || v > 1.0) { continue; }
        take(scene, i, t, float2(u, v) * float2(scene.size), -1.0, 1.0, hit);
    }
}

bool hit_box(StorageBuffer<float4> nodes, uint node, float3 point, float3 inverse,
             float min_t, float max_t) {
    float3 low = nodes[node * 2u].xyz;
    float3 high = nodes[node * 2u + 1u].xyz;
    if (low.x > high.x) { return false; }
    float3 t0 = (low - point) * inverse;
    float3 t1 = (high - point) * inverse;
    float3 near = min(t0, t1);
    float3 far = max(t0, t1);
    float enter = max(max(near.x, near.y), max(near.z, min_t));
    float leave = min(min(far.x, far.y), min(far.z, max_t));
    return enter <= leave;
}

// Nearest hit on plane `i` inside (min_t, max_t); `t = max_t` when missed.
Hit intersect(Scene scene, uint i, float3 point, float3 dir, float min_t, float max_t) {
    Hit hit = { max_t, float4(0.0) };
    if (!is_solid(scene, i)) {
        float2 slope = scene.planes[i * 5u].yz;
        float denominator = dir.z - dot(slope, dir.xy);
        if (abs(denominator) < 1e-6) { return hit; }
        float t = (plane_depth(scene, i, point.xy) - point.z) / denominator;
        if (t <= min_t || t >= max_t) { return hit; }
        float4 texel = texel_at(scene, i, int2(point.xy + dir.xy * t));
        if (texel.a > 0.0 || any(texel.rgb > float3(0.0))) {
            hit.t = t;
            hit.color = texel;
        }
        return hit;
    }
    for (uint cap = 0u; cap < 2u; cap++) {
        hit_cap(scene, i, cap, point, dir, min_t, hit);
    }
    StorageBuffer<float4> nodes = ngpu_scattered<float4>(
        NonUniformResourceIndex(uint(scene.planes[i * 5u + 4u].z)));
    float3 safe = float3(abs(dir.x) < 1e-9 ? 1e-9 : dir.x,
                         abs(dir.y) < 1e-9 ? 1e-9 : dir.y,
                         abs(dir.z) < 1e-9 ? 1e-9 : dir.z);
    float3 inverse = 1.0 / safe;
    // One pending sibling per level of the 18-level hierarchy.
    uint stack[20];
    stack[0] = 1u;
    uint pending = 1u;
    while (pending > 0u) {
        uint node = stack[--pending];
        if (!hit_box(nodes, node, point, inverse, min_t, hit.t)) { continue; }
        if (node >= SEGMENTS) {
            hit_segment(scene, i, node - SEGMENTS, point, dir, min_t, hit);
        } else {
            stack[pending++] = node * 2u;
            stack[pending++] = node * 2u + 1u;
        }
    }
    return hit;
}

float transmittance(Scene scene, uint self_index, float3 point, float3 dir,
                    float max_dist) {
    float visible = 1.0;
    for (uint i = 0u; i < scene.count; i++) {
        if (i == self_index) { continue; }
        visible *= 1.0 - intersect(scene, i, point, dir, 0.5, max_dist).color.a;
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
        Hit best = { EMPTY, float4(0.0) };
        for (uint i = 0u; i < scene.count; i++) {
            if (i == self_index) { continue; }
            Hit hit = intersect(scene, i, point, dir, last, best.t);
            if (hit.t < best.t) { best = hit; }
        }
        if (best.t >= EMPTY) { break; }
        color += best.color.rgb * visible;
        visible *= 1.0 - best.color.a;
        last = best.t;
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
        float emissive = scene.planes[i * 5u + 2u].z;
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
        float4 surface = planes[i * 5u + 2u];
        if (lit) {
            float3 point = float3(pixel, depths[n]);
            float3 normal = normalize(float3(slope_at(scene, i, pixel), -1.0));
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
        uint blend = uint(planes[i * 5u].w);
        float3 under = alpha > 0.0 ? rgb / alpha : float3(0.0);
        float3 mixed = float3(blend_channel(under.r, source.r, blend),
                              blend_channel(under.g, source.g, blend),
                              blend_channel(under.b, source.b, blend));
        float3 blended = lerp(source, mixed, alpha);
        rgb = blended * a + rgb * (1.0 - a);
        alpha = a + alpha * (1.0 - a);
        if (a > 0.5) {
            float4 matrix = planes[i * 5u + 1u];
            velocity = float2(dot(matrix.xy, pixel), dot(matrix.zw, pixel)) + surface.xy;
            depth = depths[n];
        }
    }
    color_out[id.xy] = float4(rgb, alpha);
    depth_out[id.xy] = float4(depth, 0.0, 0.0, 1.0);
    velocity_out[id.xy] = float4(velocity, 0.0, 1.0);
}
