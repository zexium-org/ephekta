import ngpu_std;

// Computer-vision Canny edge detection (slice 6) over gray
// (R32Float) images. Kornia-imgproc's canny is byte-for-byte
// with cv2.Canny on u8 images (aperture 3); ephekta keeps
// the whole integer pipeline and quantizes gray values to
// 256 levels first (non-positive/NaN = 0, at or above 1 =
// 255, else round-half-to-even(value * 255), as in
// cv_hist.slang). Thresholds are therefore in the same
// 0..=255 Sobel-magnitude units as kornia/cv2, and the
// output is 1.0 on edges, 0.0 elsewhere (kornia's 255/0).
//
// Mode 0: Sobel 3x3 gradients (replicate borders) packed
// into the grad buffer (dx + 2048, dy + 2048 in 16 bits
// each; |dx|, |dy| <= 1020) and magnitude |dx| + |dy| (L1)
// or dx*dx + dy*dy (L2) into the mag buffer.
// Mode 1: non-maximum suppression with OpenCV's fixed-point
// sector test (TG22 = 13573 = tan(22.5 deg) * 2^15) and its
// exact tie-break asymmetries (horizontal > left, >= right;
// vertical > up, >= down; diagonal strictly > both with
// s = sign(dx ^ dy)). Neighbours outside the image have
// magnitude 0, as in kornia's zero ring. Labels: 0 = weak
// candidate, 1 = non-edge, 2 = strong edge.
// Mode 2: one hysteresis sweep. Each candidate thread loops
// up to 64 times: if any of its 8 neighbours is an edge it
// becomes an edge and bumps the changed counter. Labels only
// ever move candidate -> edge, so the host relaunches until
// a sweep reports no change; that sweep proves the
// reachability fixpoint (every candidate saw final neighbour
// labels), which is the same set kornia's stack flood and
// tile-worklist hysteresis compute.
// Mode 3: finalize, dst = (label == 2) ? 1.0 : 0.0.
//
// Push words: width, height, mode, low (i32 bits), high
// (i32 bits), l2 flag. Threshold preparation (swap if
// reversed, L2 clamp to 32767 and square, floor) is done by
// the host, mirroring kornia.
//
// Adapted from kornia-rs (https://github.com/kornia/kornia-rs),
// licensed under the Apache License, Version 2.0, rewritten in
// Slang compute for ephekta's texture types.

uint quantize(float v) {
    if (!(v > 0.0)) { return 0u; }
    if (v >= 1.0) { return 255u; }
    float scaled = v * 255.0;
    float base = floor(scaled);
    float frac = scaled - base;
    uint level = uint(base);
    if (frac > 0.5 || (frac == 0.5 && (level & 1u) == 1u)) {
        level += 1u;
    }
    return min(level, 255u);
}

int level_at(Interpolated<float4> src, int2 p, uint2 size) {
    int2 c = clamp(p, int2(0, 0), int2(size) - 1);
    return int(quantize(src.Load(int3(c, 0)).r));
}

uint mag_at(Scattered<uint> mag, int2 p, uint2 size) {
    if (p.x < 0 || p.y < 0 || p.x >= int(size.x)
        || p.y >= int(size.y)) {
        return 0u;
    }
    return mag[uint(p.y) * size.x + uint(p.x)];
}

[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_main(DirectSpatial<float> dst, Interpolated<float4> src,
             Scattered<uint> mag, Scattered<uint> grad,
             Scattered<Interlocked<uint>> labels,
             Scattered<Interlocked<uint>> changed,
             uint width, uint height, uint mode,
             uint low_bits, uint high_bits, uint l2,
             ThreadId id) {
    if (id.x >= width || id.y >= height) { return; }
    uint2 size = uint2(width, height);
    int2 p = int2(id.xy);
    uint index = id.y * width + id.x;

    if (mode == 0u) {
        int a = level_at(src, p + int2(-1, -1), size);
        int b = level_at(src, p + int2(0, -1), size);
        int c = level_at(src, p + int2(1, -1), size);
        int d = level_at(src, p + int2(-1, 0), size);
        int f = level_at(src, p + int2(1, 0), size);
        int g = level_at(src, p + int2(-1, 1), size);
        int h = level_at(src, p + int2(0, 1), size);
        int i = level_at(src, p + int2(1, 1), size);
        int dx = (c + 2 * f + i) - (a + 2 * d + g);
        int dy = (g + 2 * h + i) - (a + 2 * b + c);
        grad[index] = uint(dx + 2048) | (uint(dy + 2048) << 16u);
        mag[index] = l2 != 0u
            ? uint(dx * dx + dy * dy)
            : uint(abs(dx) + abs(dy));
        return;
    }

    if (mode == 1u) {
        int low = int(low_bits);
        int high = int(high_bits);
        int m = int(mag[index]);
        uint label = 1u;
        if (m > low) {
            uint packed = grad[index];
            int xs = int(packed & 0xffffu) - 2048;
            int ys = int(packed >> 16u) - 2048;
            int x = abs(xs);
            int y15 = abs(ys) << 15;
            int tg22x = x * 13573;
            bool is_max;
            if (y15 < tg22x) {
                is_max = m > int(mag_at(mag, p + int2(-1, 0), size))
                    && m >= int(mag_at(mag, p + int2(1, 0), size));
            } else if (y15 > tg22x + (x << 16)) {
                is_max = m > int(mag_at(mag, p + int2(0, -1), size))
                    && m >= int(mag_at(mag, p + int2(0, 1), size));
            } else {
                int s = (xs ^ ys) < 0 ? -1 : 1;
                is_max = m > int(mag_at(mag, p + int2(-s, -1), size))
                    && m > int(mag_at(mag, p + int2(s, 1), size));
            }
            if (is_max) {
                label = m > high ? 2u : 0u;
            }
        }
        InterlockedStore(labels[index], label);
        return;
    }

    if (mode == 2u) {
        if (InterlockedLoad(labels[index]) != 0u) { return; }
        for (uint iter = 0u; iter < 64u; iter++) {
            bool touches_edge = false;
            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    if (dx == 0 && dy == 0) { continue; }
                    int2 q = p + int2(dx, dy);
                    if (q.x < 0 || q.y < 0 || q.x >= int(width)
                        || q.y >= int(height)) {
                        continue;
                    }
                    uint n = uint(q.y) * width + uint(q.x);
                    if (InterlockedLoad(labels[n]) == 2u) {
                        touches_edge = true;
                    }
                }
            }
            if (touches_edge) {
                InterlockedStore(labels[index], 2u);
                InterlockedAdd(changed[0], 1u);
                return;
            }
        }
        return;
    }

    dst[id.xy] = InterlockedLoad(labels[index]) == 2u ? 1.0 : 0.0;
}
