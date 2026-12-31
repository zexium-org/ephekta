import ngpu_std;

// Computer-vision region kernels (slice 8) over gray
// (R32Float) images: integral image, exact Euclidean
// distance transform, and connected-component labeling.
//
// Mode 0/1: integral image (inclusive summed-area table,
// same size, no zero row/column), kornia-imgproc's
// two-pass form. Mode 0 is the per-row prefix sum
// R(x, y) = src(x, y) + R(x - 1, y), one thread per row;
// mode 1 sweeps each column top to bottom,
// I(x, y) = I(x, y - 1) + R(x, y), one thread per column.
// The addition order matches kornia's CPU and CUDA tables.
//
// Mode 2/3: Euclidean distance transform of a binary image
// (foreground is value > 0), kornia-imgproc's separable
// Felzenszwalb-Huttenlocher parabolic-envelope transform:
// mode 2 runs the 1D transform along each row (one thread
// per row) writing squared distances, mode 3 along each
// column (one thread per column) writing the square root.
// The envelope index/boundary arrays live in the buf0/buf1
// scratch buffers (one row- or column-sized slice per
// thread). Background starts at squared distance 1e20, so
// an image with no foreground yields 1e10 everywhere, as
// in kornia. Kornia runs the 1D passes in f64; here f32,
// so squared distances above 2^24 lose integer precision
// in the intermediate, as kornia's f32 storage does.
//
// Mode 4/5: connected-component labeling of the nonzero
// pixels (NaN is background), Playne-Stephenson label
// equivalence as in kornia's CUDA CCL: mode 4 seeds each
// foreground pixel's label (buf0) with its own linear
// index + 1 (0 = background), mode 5 relaxes each label
// to the minimum foreground neighbour label (aux = 4 or 8
// connectivity) with atomicMin, bumping changed[0] on
// every decrease. The host relaunches mode 5 until a
// sweep decreases nothing; that sweep proves the fixpoint
// where every component holds its minimum index + 1, the
// same canonical labeling kornia's min-index union-find
// and cv2's SAUF produce before renumbering.
//
// Push words: width, height, mode, aux.
//
// Adapted from kornia-rs (https://github.com/kornia/kornia-rs),
// licensed under the Apache License, Version 2.0, rewritten in
// Slang compute for ephekta's texture types.

static const float EDT_INF = 1.0e20;

float edt_f(Interpolated<float4> src, int2 p, bool seed_binary) {
    float v = src.Load(int3(p, 0)).r;
    return seed_binary ? (v > 0.0 ? 0.0 : EDT_INF) : v;
}

// One Felzenszwalb-Huttenlocher 1D squared-distance
// transform along (origin, stride). Envelope indices go
// to buf0[v_base..], boundaries (f32 bits) to
// buf1[z_base..] (n + 1 entries).
void edt_1d(Interpolated<float4> src, DirectSpatial<float> dst,
            Scattered<Interlocked<uint>> buf0, Scattered<uint> buf1,
            int2 origin, int2 stride, uint n,
            uint v_base, uint z_base,
            bool seed_binary, bool take_sqrt) {
    uint k = 0u;
    InterlockedStore(buf0[v_base], 0u);
    buf1[z_base] = asuint(-1.0 / 0.0);
    buf1[z_base + 1u] = asuint(1.0 / 0.0);
    for (uint q = 1u; q < n; q++) {
        float fq = edt_f(src, origin + stride * int(q), seed_binary);
        for (;;) {
            uint r = InterlockedLoad(buf0[v_base + k]);
            float fr = edt_f(src, origin + stride * int(r),
                             seed_binary);
            float numerator = (fq - fr)
                + float(int(q) - int(r)) * float(int(q) + int(r));
            float s = numerator / (2.0 * float(int(q) - int(r)));
            if (s <= asfloat(buf1[z_base + k])) {
                if (k == 0u) { break; }
                k -= 1u;
            } else {
                k += 1u;
                InterlockedStore(buf0[v_base + k], q);
                buf1[z_base + k] = asuint(s);
                buf1[z_base + k + 1u] = asuint(1.0 / 0.0);
                break;
            }
        }
    }
    k = 0u;
    for (uint q = 0u; q < n; q++) {
        while (asfloat(buf1[z_base + k + 1u]) < float(q)) {
            k += 1u;
        }
        uint r = InterlockedLoad(buf0[v_base + k]);
        float fr = edt_f(src, origin + stride * int(r), seed_binary);
        float dist = float(int(q) - int(r));
        float d = dist * dist + fr;
        dst[uint2(origin + stride * int(q))] =
            take_sqrt ? sqrt(d) : d;
    }
}

[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_main(DirectSpatial<float> dst, Interpolated<float4> src,
             Scattered<Interlocked<uint>> buf0, Scattered<uint> buf1,
             Scattered<Interlocked<uint>> changed,
             uint width, uint height, uint mode, uint aux,
             ThreadId id) {
    if (mode == 0u) {
        // Integral row prefix: one thread per row.
        if (id.x != 0u || id.y >= height) { return; }
        float sum = 0.0;
        for (uint x = 0u; x < width; x++) {
            sum += src.Load(int3(int(x), int(id.y), 0)).r;
            dst[uint2(x, id.y)] = sum;
        }
        return;
    }
    if (mode == 1u) {
        // Integral column sweep: one thread per column.
        if (id.y != 0u || id.x >= width) { return; }
        float sum = 0.0;
        for (uint y = 0u; y < height; y++) {
            sum += src.Load(int3(int(id.x), int(y), 0)).r;
            dst[uint2(id.x, y)] = sum;
        }
        return;
    }
    if (mode == 2u) {
        // EDT row pass: one thread per row.
        if (id.x != 0u || id.y >= height) { return; }
        edt_1d(src, dst, buf0, buf1, int2(0, int(id.y)),
               int2(1, 0), width, id.y * width,
               id.y * (width + 1u), true, false);
        return;
    }
    if (mode == 3u) {
        // EDT column pass: one thread per column.
        if (id.y != 0u || id.x >= width) { return; }
        edt_1d(src, dst, buf0, buf1, int2(int(id.x), 0),
               int2(0, 1), height, id.x * height,
               id.x * (height + 1u), false, true);
        return;
    }
    if (id.x >= width || id.y >= height) { return; }
    uint index = id.y * width + id.x;
    if (mode == 4u) {
        float v = src.Load(int3(int2(id.xy), 0)).r;
        InterlockedStore(buf0[index],
                         (v != 0.0 && v == v) ? index + 1u : 0u);
        return;
    }
    // Mode 5: label relaxation. Labels only decrease, so a
    // sweep with no decrease proves the fixpoint.
    uint own = InterlockedLoad(buf0[index]);
    if (own == 0u) { return; }
    for (uint iter = 0u; iter < 32u; iter++) {
        uint best = own;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                if (dx == 0 && dy == 0) { continue; }
                if (aux == 4u && dx != 0 && dy != 0) { continue; }
                int2 q = int2(id.xy) + int2(dx, dy);
                if (q.x < 0 || q.y < 0 || q.x >= int(width)
                    || q.y >= int(height)) {
                    continue;
                }
                uint label = InterlockedLoad(
                    buf0[uint(q.y) * width + uint(q.x)]);
                if (label != 0u && label < best) { best = label; }
            }
        }
        if (best >= own) { return; }
        InterlockedMin(buf0[index], best);
        InterlockedAdd(changed[0], 1u);
        own = best;
    }
}
