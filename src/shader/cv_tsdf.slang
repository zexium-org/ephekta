import ngpu_std;

// Computer-vision TSDF fusion (slice 5): projective
// integration of a depth image into a dense TSDF volume and
// raycasting of depth/normal maps back out of it.
//
// The volume is a scattered buffer of float4 voxels
// (tsdf, weight, 0, 0), x fastest, over a bounded grid:
// voxel (x, y, z) has centre
// origin + (voxel + 0.5) * voxel_size. Kornia-3d's volume is
// a sparse hash of blocks over an unbounded grid; ephekta
// keeps the per-voxel math and bounds the grid instead, so
// integration is one thread per voxel with no allocation
// pass. The math follows kornia-3d / kornia-oxide-kernels
// tsdf_core: projective signed distance sdf = d - z for the
// voxel centre projected into the sensor, skipped below
// -truncation, normalised by 1/truncation and clamped to
// [-1, 1], folded in as a running mean
// t += (tsd - t) / (w + 1) with the weight capped at
// max_weight. Depth samples are metres; a sample is a
// measurement iff finite, positive, and inside
// [range_min, range_max).
//
// Raycasting marches camera z from depth_min in steps of at
// least one voxel (further while the TSDF value allows:
// step = max(voxel_size, f * truncation), as in kornia),
// through voxels whose weight reaches the threshold, to the
// first + -> - zero crossing, linearly interpolated. The
// normal is the trilinear gradient of the 8 surrounding
// voxel centres, rotated into the camera frame and flipped
// to face the camera; zero when any corner is unobserved.
// Misses write depth 0 and normal (0, 0, 0, 0); hits write
// (normal.xyz, 1). Outside-the-grid and low-weight samples
// reset the crossing search and step one voxel (kornia jumps
// over unallocated blocks instead; the dense grid has none).
//
// Coordinate evaluation uses explicit fma in the CPU
// reference's nesting order, as in cv_warp.slang, so results
// do not depend on backend dot-product contraction.
//
// Params buffer rows (float4):
//   0: fx, fy, cx, cy
//   1: origin.xyz, voxel_size
//   2: dims.xyz (as float), truncation
//   3..5: pose rows (rotation row, translation) —
//         sensor_from_volume for integrate,
//         volume_from_sensor for raycast
//   6: range_min, range_max, max_weight (integrate) /
//      weight_threshold (raycast), inv_truncation
//   7: image width, image height, inv_fx, inv_fy
//   8..10: camera_from_volume rotation rows (raycast only)
//   11: max_steps (raycast), 0, 0, 0
// Push words: count (voxels or pixels), mode
// (0 integrate, 1 raycast). One thread per voxel/pixel,
// flattened x fastest.

float3 pose_point(BufRO<float4> params, float3 p) {
    float4 r0 = params[3];
    float4 r1 = params[4];
    float4 r2 = params[5];
    return float3(fma(r0.x, p.x, fma(r0.y, p.y, fma(r0.z, p.z, r0.w))),
                  fma(r1.x, p.x, fma(r1.y, p.y, fma(r1.z, p.z, r1.w))),
                  fma(r2.x, p.x, fma(r2.y, p.y, fma(r2.z, p.z, r2.w))));
}

float3 pose_dir(BufRO<float4> params, float3 p) {
    float4 r0 = params[3];
    float4 r1 = params[4];
    float4 r2 = params[5];
    return float3(fma(r0.x, p.x, fma(r0.y, p.y, r0.z * p.z)),
                  fma(r1.x, p.x, fma(r1.y, p.y, r1.z * p.z)),
                  fma(r2.x, p.x, fma(r2.y, p.y, r2.z * p.z)));
}

uint voxel_index(uint3 g, uint3 dims) {
    return g.x + dims.x * (g.y + dims.y * g.z);
}

// TSDF value at integer voxel g, or NaN when g is outside the
// grid or its weight is below the threshold.
float sample_voxel(Scattered<float4> volume, int3 g, uint3 dims,
                   float weight_threshold) {
    if (g.x < 0 || g.y < 0 || g.z < 0 || g.x >= int(dims.x)
        || g.y >= int(dims.y) || g.z >= int(dims.z)) {
        return asfloat(0x7fc00000u);
    }
    float4 voxel = volume[voxel_index(uint3(g), dims)];
    return voxel.y >= weight_threshold
        ? voxel.x : asfloat(0x7fc00000u);
}

float lerp_fma(float a, float b, float t) {
    return fma(t, b - a, a);
}

// Camera-frame normal at volume point p from the trilinear
// gradient of the 8 surrounding voxel centres, facing the
// camera; zero unless all 8 corners are observed.
float3 raycast_normal(Scattered<float4> volume, BufRO<float4> params,
                      float3 p, float3 vertex) {
    float3 origin = params[1].xyz;
    float voxel_size = params[1].w;
    uint3 dims = uint3(params[2].xyz);
    float weight_threshold = params[6].z;
    float3 q = (p - origin) / voxel_size - 0.5;
    int3 g0 = int3(floor(q));
    float3 al = q - float3(g0);
    float f[8];
    for (uint i = 0u; i < 8u; i++) {
        int3 g = g0 + int3(int(i & 1u), int((i >> 1) & 1u),
                           int((i >> 2) & 1u));
        f[i] = sample_voxel(volume, g, dims, weight_threshold);
        if (!(f[i] == f[i])) { return float3(0.0, 0.0, 0.0); }
    }
    float3 grad = float3(
        lerp_fma(lerp_fma(f[1] - f[0], f[3] - f[2], al.y),
                 lerp_fma(f[5] - f[4], f[7] - f[6], al.y), al.z),
        lerp_fma(lerp_fma(f[2] - f[0], f[3] - f[1], al.x),
                 lerp_fma(f[6] - f[4], f[7] - f[5], al.x), al.z),
        lerp_fma(lerp_fma(f[4] - f[0], f[5] - f[1], al.x),
                 lerp_fma(f[6] - f[2], f[7] - f[3], al.x), al.y));
    float4 c0 = params[8];
    float4 c1 = params[9];
    float4 c2 = params[10];
    float3 gc = float3(
        fma(c0.x, grad.x, fma(c0.y, grad.y, c0.z * grad.z)),
        fma(c1.x, grad.x, fma(c1.y, grad.y, c1.z * grad.z)),
        fma(c2.x, grad.x, fma(c2.y, grad.y, c2.z * grad.z)));
    float l2 = fma(gc.x, gc.x, fma(gc.y, gc.y, gc.z * gc.z));
    if (!(l2 > 0.0)) { return float3(0.0, 0.0, 0.0); }
    float inv = 1.0 / sqrt(l2);
    float3 n = gc * inv;
    if (fma(n.x, vertex.x, fma(n.y, vertex.y, n.z * vertex.z)) > 0.0) {
        n = -n;
    }
    return n;
}

[ngpu_compute]
[numthreads(64, 1, 1)]
void cs_main(DirectSpatial<float> dst_depth,
             DirectSpatial<float4> dst_normal,
             Interpolated<float4> depth_src,
             Scattered<float4> volume, BufRO<float4> params,
             uint count, uint mode, ThreadId id) {
    if (id.x >= count) { return; }
    float4 intrinsics = params[0];
    float3 origin = params[1].xyz;
    float voxel_size = params[1].w;
    uint3 dims = uint3(params[2].xyz);
    float truncation = params[2].w;
    float range_min = params[6].x;
    float range_max = params[6].y;

    if (mode == 0u) {
        uint index = id.x;
        uint3 g = uint3(index % dims.x,
                        (index / dims.x) % dims.y,
                        index / (dims.x * dims.y));
        float3 centre = float3(
            fma(float(g.x) + 0.5, voxel_size, origin.x),
            fma(float(g.y) + 0.5, voxel_size, origin.y),
            fma(float(g.z) + 0.5, voxel_size, origin.z));
        float3 s = pose_point(params, centre);
        if (!(s.z >= range_min)) { return; }
        float iz = 1.0 / s.z;
        float u = fma(intrinsics.x, s.x * iz, intrinsics.z);
        float v = fma(intrinsics.y, s.y * iz, intrinsics.w);
        float uh = u + 0.5;
        float vh = v + 0.5;
        float img_w = params[7].x;
        float img_h = params[7].y;
        if (!(uh >= 0.0 && uh < img_w && vh >= 0.0 && vh < img_h)) {
            return;
        }
        float d = depth_src.Load(int3(int(uh), int(vh), 0)).r;
        if (!(d > 0.0 && d < asfloat(0x7f800000u)
              && d >= range_min && d < range_max)) {
            return;
        }
        float sdf = d - s.z;
        if (!(sdf >= -truncation)) { return; }
        float tsd = sdf < truncation ? sdf * params[6].w : 1.0;
        tsd = min(max(tsd, -1.0), 1.0);
        float4 voxel = volume[index];
        float n = voxel.y + 1.0;
        float t = fma(tsd - voxel.x, 1.0 / n, voxel.x);
        float w = min(n, params[6].z);
        volume[index] = float4(t, w, 0.0, 0.0);
        return;
    }

    uint img_w = uint(params[7].x);
    uint2 pixel = uint2(id.x % img_w, id.x / img_w);
    float xn = (float(pixel.x) - intrinsics.z) * params[7].z;
    float yn = (float(pixel.y) - intrinsics.w) * params[7].w;
    float3 dir = pose_dir(params, float3(xn, yn, 1.0));
    float3 ray_origin = float3(params[3].w, params[4].w, params[5].w);
    float weight_threshold = params[6].z;
    uint max_steps = uint(params[11].x);
    float z = range_min;
    float prev_f = 0.0;
    float prev_z = 0.0;
    bool prev_valid = false;
    float hit_z = 0.0;
    bool hit = false;
    for (uint step = 0u; step < max_steps; step++) {
        if (!(z < range_max)) { break; }
        float3 p = float3(fma(dir.x, z, ray_origin.x),
                          fma(dir.y, z, ray_origin.y),
                          fma(dir.z, z, ray_origin.z));
        int3 g = int3(floor((p - origin) / voxel_size));
        float f = sample_voxel(volume, g, dims, weight_threshold);
        if (!(f == f)) {
            prev_valid = false;
            z += voxel_size;
            continue;
        }
        if (prev_valid && prev_f >= 0.0 && f < 0.0) {
            float a = prev_f / (prev_f - f);
            hit_z = fma(a, z - prev_z, prev_z);
            hit = true;
            break;
        }
        prev_f = f;
        prev_z = z;
        prev_valid = true;
        float advance = f * truncation;
        z += advance > voxel_size ? advance : voxel_size;
    }
    if (!hit) {
        dst_depth[pixel] = 0.0;
        dst_normal[pixel] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    float3 vertex = float3(xn * hit_z, yn * hit_z, hit_z);
    float3 point = float3(fma(dir.x, hit_z, ray_origin.x),
                          fma(dir.y, hit_z, ray_origin.y),
                          fma(dir.z, hit_z, ray_origin.z));
    float3 normal = raycast_normal(volume, params, point, vertex);
    dst_depth[pixel] = hit_z;
    dst_normal[pixel] = float4(normal, 1.0);
}
