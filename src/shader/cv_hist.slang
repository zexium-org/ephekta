import ngpu_std;

// Computer-vision histogram processing (slice 6): histogram
// counting, histogram equalization, and CLAHE over gray
// (R32Float) images. Kornia-imgproc works on u8 images;
// ephekta's gray values are floats, so every kernel here
// first quantizes to a 256-level value exactly as the CPU
// reference does: non-positive and NaN values are level 0,
// values at or above 1 are level 255, anything between is
// round-half-to-even(value * 255). Outputs are level / 255.
//
// Mode 0 counts a histogram: bin (level * num_bins) / 256,
// integer arithmetic, atomic adds (kornia's compute_histogram
// binning). Mode 1 builds the equalization LUT from a 256-bin
// histogram in one thread: lut[i] = round-half-to-even(
// (cdf[i] - cdf_min) * (255 / (total - cdf_min))), clamped,
// identity for a constant image (kornia's equalize_lut, itself
// byte-exact with cv2.equalizeHist). Mode 2 applies that LUT.
//
// Mode 3 counts per-tile histograms for CLAHE over the
// virtually reflect-101-extended image (dispatch covers the
// extended size; the padding rule is kornia's: only when both
// axes divide by the grid is there no padding, otherwise both
// axes pad by tiles - size % tiles). Mode 4 builds one tile
// LUT per thread: integer clip limit, two-phase excess
// redistribution (uniform batch, then residual with stride
// max(256 / residual, 1)), cdf scaled by 255 / tile_area with
// round-half-to-even. Mode 5 blends the four surrounding
// tile LUTs bilinearly with explicit fma in kornia's nesting
// order, so the result does not depend on backend contraction.
//
// Params buffer rows (float4):
//   0: width, height, src_width, src_height
//   1: tiles_x, tiles_y, tile_w, tile_h
//   2: clip_limit (integer, 0 disables), lut_scale,
//      inv_tile_w, inv_tile_h
//   3: total pixels, num_bins, 0, 0
// Push word: mode. Sizes and counts are exact in f32 at the
// validated caps.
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

int rint_ties_even(float v) {
    float base = floor(v);
    float frac = v - base;
    int result = int(base);
    if (frac > 0.5 || (frac == 0.5 && (result & 1) != 0)) {
        result += 1;
    }
    return result;
}

int reflect_101(int p, int len) {
    if (len <= 1) { return 0; }
    int period = 2 * len - 2;
    int m = p % period;
    if (m < 0) { m += period; }
    return m < len ? m : period - m;
}

uint load_level(Interpolated<float4> src, int2 p) {
    return quantize(src.Load(int3(p, 0)).r);
}

[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_main(DirectSpatial<float> dst, Interpolated<float4> src,
             Scattered<Interlocked<uint>> hist,
             Scattered<uint> lut, BufRO<float4> params,
             uint mode, ThreadId id) {
    float4 p0 = params[0];
    float4 p1 = params[1];
    float4 p2 = params[2];
    float4 p3 = params[3];
    uint width = uint(p0.x);
    uint height = uint(p0.y);

    if (mode == 1u) {
        // Equalization LUT, one thread.
        if (id.x != 0u || id.y != 0u) { return; }
        uint total = uint(p3.x);
        uint cdf[256];
        uint acc = 0u;
        uint cdf_min = 0u;
        for (uint i = 0u; i < 256u; i++) {
            acc += InterlockedLoad(hist[i]);
            cdf[i] = acc;
            if (cdf_min == 0u && acc > 0u) { cdf_min = acc; }
        }
        if (total == cdf_min) {
            for (uint i = 0u; i < 256u; i++) { lut[i] = i; }
            return;
        }
        float scale = 255.0 / float(total - cdf_min);
        for (uint i = 0u; i < 256u; i++) {
            int diff = int(cdf[i]) - int(cdf_min);
            int v = rint_ties_even(float(diff) * scale);
            lut[i] = uint(clamp(v, 0, 255));
        }
        return;
    }

    if (mode == 4u) {
        // One CLAHE tile LUT per thread; dispatch is the grid.
        uint tiles_x = uint(p1.x);
        uint tiles_y = uint(p1.y);
        if (id.x >= tiles_x || id.y >= tiles_y) { return; }
        uint base = (id.y * tiles_x + id.x) * 256u;
        int bins[256];
        for (uint i = 0u; i < 256u; i++) {
            bins[i] = int(InterlockedLoad(hist[base + i]));
        }
        int clip = int(p2.x);
        if (clip > 0) {
            int clipped = 0;
            for (uint i = 0u; i < 256u; i++) {
                if (bins[i] > clip) {
                    clipped += bins[i] - clip;
                    bins[i] = clip;
                }
            }
            int batch = clipped / 256;
            int residual = clipped - batch * 256;
            for (uint i = 0u; i < 256u; i++) { bins[i] += batch; }
            if (residual != 0) {
                int step = max(256 / residual, 1);
                int i = 0;
                while (i < 256 && residual > 0) {
                    bins[i] += 1;
                    i += step;
                    residual -= 1;
                }
            }
        }
        int sum = 0;
        for (uint i = 0u; i < 256u; i++) {
            sum += bins[i];
            int v = rint_ties_even(float(sum) * p2.y);
            lut[base + i] = uint(clamp(v, 0, 255));
        }
        return;
    }

    if (id.x >= width || id.y >= height) { return; }
    int2 p = int2(id.xy);

    if (mode == 0u) {
        uint level = load_level(src, p);
        uint bin = (level * uint(p3.y)) / 256u;
        InterlockedAdd(hist[bin], 1u);
        return;
    }

    if (mode == 3u) {
        // Tile histogram over the extended image; width/height
        // here are the extended size, src size is in p0.zw.
        int2 sp = int2(reflect_101(p.x, int(p0.z)),
                       reflect_101(p.y, int(p0.w)));
        uint level = load_level(src, sp);
        uint tile = (id.y / uint(p1.w)) * uint(p1.x)
            + id.x / uint(p1.z);
        InterlockedAdd(hist[tile * 256u + level], 1u);
        return;
    }

    uint level = load_level(src, p);
    if (mode == 2u) {
        dst[id.xy] = float(lut[level]) / 255.0;
        return;
    }

    // Mode 5: CLAHE bilinear tile-LUT blend.
    uint tiles_x = uint(p1.x);
    uint tiles_y = uint(p1.y);
    float txf = fma(float(id.x), p2.z, -0.5);
    float tyf = fma(float(id.y), p2.w, -0.5);
    int tx1 = int(floor(txf));
    int ty1 = int(floor(tyf));
    float xa = txf - float(tx1);
    float ya = tyf - float(ty1);
    float xa1 = 1.0 - xa;
    float ya1 = 1.0 - ya;
    uint ix1 = uint(max(tx1, 0));
    uint ix2 = uint(min(tx1 + 1, int(tiles_x) - 1));
    uint iy1 = uint(max(ty1, 0));
    uint iy2 = uint(min(ty1 + 1, int(tiles_y) - 1));
    float l00 = float(lut[(iy1 * tiles_x + ix1) * 256u + level]);
    float l01 = float(lut[(iy1 * tiles_x + ix2) * 256u + level]);
    float l10 = float(lut[(iy2 * tiles_x + ix1) * 256u + level]);
    float l11 = float(lut[(iy2 * tiles_x + ix2) * 256u + level]);
    float i1 = fma(l00, xa1, l01 * xa);
    float i2 = fma(l10, xa1, l11 * xa);
    float res = fma(i1, ya1, i2 * ya);
    dst[id.xy] = float(clamp(rint_ties_even(res), 0, 255)) / 255.0;
}
