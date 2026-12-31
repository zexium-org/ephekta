import ngpu_std;

// Computer-vision SIFT (slice 7): DoG subtraction and octave
// decimation, 26-neighbour extrema detection with quadratic
// refinement, and orientation assignment plus 128-element
// descriptor computation, over gray (R32Float) planes.
//
// The algorithm follows kornia-imgproc's features::sift
// (OpenCV-compatible SIFT): 5 px image border, at most five
// quadratic refinement steps, contrast and principal-
// curvature edge rejection, a 36-bin orientation histogram
// over a 4.5*sigma radius with Gaussian weights at
// 1.5*sigma, [1,4,6,4,1]/16 smoothing, secondary peaks at
// 0.8 of the maximum (at most four kept), and the 4x4x8
// descriptor with trilinear voting, 0.2 magnitude clamping,
// renormalization, and 512x scaling saturated to 0..255.
// Gray values are floats around [0, 1] where kornia works
// on 0..255, so contrast thresholds are in gray units.
// Gradient dy is up-minus-down, as in kornia, so angles are
// counter-clockwise in image coordinates; the descriptor
// rotation uses the flipped angle (360 - angle), again as
// kornia's descriptor_inputs does.
//
// Modes:
//   0: dst = src0 - src1 (one DoG plane)
//   1: dst[x, y] = src0[2x, 2y] (octave decimation)
//   2: extrema of src2 against src1/src3, refined over
//      src0..src4 (DoG layers layer-2..layer+2); survivors
//      append (x, y, layer + xi, response) in octave
//      coordinates through the atomic counter
//   3: orientation + descriptor, one thread per input
//      keypoint (x, y, sigma_octave, response) over src0;
//      each input owns four output slots of 33 float4 in
//      desc: a header (angle, valid, 0, 0) and the
//      descriptor as 32 float4
// Params rows (float4):
//   0: width, height, capacity-or-count, layer
//   1: prefilter threshold, contrast, edge, layers
// Push word: mode.
//
// Adapted from kornia-rs (https://github.com/kornia/kornia-rs),
// licensed under the Apache License, Version 2.0, rewritten in
// Slang compute for ephekta's texture types.

static const float SIFT_PI = 3.14159265358979;

float load_plane(Interpolated<float4> src, int2 p) {
    return src.Load(int3(p, 0)).r;
}

// DoG plane by relative index 0..4 (layer-2..layer+2).
float load_dog(Interpolated<float4> s0, Interpolated<float4> s1,
               Interpolated<float4> s2, Interpolated<float4> s3,
               Interpolated<float4> s4, int rel, int2 p) {
    if (rel == 0) { return load_plane(s0, p); }
    if (rel == 1) { return load_plane(s1, p); }
    if (rel == 2) { return load_plane(s2, p); }
    if (rel == 3) { return load_plane(s3, p); }
    return load_plane(s4, p);
}

float det3(float a, float b, float c,
           float d, float e, float f,
           float g, float h, float i) {
    return a * (e * i - f * h)
         - b * (d * i - f * g)
         + c * (d * h - e * g);
}

int cv_round(float v) {
    // Round half to even, as the CPU reference.
    float base = floor(v);
    float frac = v - base;
    int result = int(base);
    if (frac > 0.5 || (frac == 0.5 && (result & 1) != 0)) {
        result += 1;
    }
    return result;
}

// Quadratic refinement of an extremum at (x, y) in the
// centre DoG plane. Returns float4(x + xc, y + xr,
// layer + xi, response), or w < 0 when rejected.
float4 refine_extremum(Interpolated<float4> s0,
                       Interpolated<float4> s1,
                       Interpolated<float4> s2,
                       Interpolated<float4> s3,
                       Interpolated<float4> s4,
                       int x, int y, int layer, int layers,
                       int width, int height,
                       float contrast, float edge) {
    int cx = x;
    int cy = y;
    int cl = layer;
    float xc = 0.0;
    float xr = 0.0;
    float xi = 0.0;
    bool converged = false;
    for (int step = 0; step < 5; step++) {
        int rel = cl - layer + 2;
        float v = load_dog(s0, s1, s2, s3, s4, rel, int2(cx, cy));
        float dxp = load_dog(s0, s1, s2, s3, s4, rel, int2(cx + 1, cy));
        float dxm = load_dog(s0, s1, s2, s3, s4, rel, int2(cx - 1, cy));
        float dyp = load_dog(s0, s1, s2, s3, s4, rel, int2(cx, cy + 1));
        float dym = load_dog(s0, s1, s2, s3, s4, rel, int2(cx, cy - 1));
        float dsp = load_dog(s0, s1, s2, s3, s4, rel + 1, int2(cx, cy));
        float dsm = load_dog(s0, s1, s2, s3, s4, rel - 1, int2(cx, cy));
        float3 grad = float3((dxp - dxm) * 0.5,
                             (dyp - dym) * 0.5,
                             (dsp - dsm) * 0.5);
        float dxx = dxp + dxm - 2.0 * v;
        float dyy = dyp + dym - 2.0 * v;
        float dss = dsp + dsm - 2.0 * v;
        float dxy = (load_dog(s0, s1, s2, s3, s4, rel, int2(cx + 1, cy + 1))
                   - load_dog(s0, s1, s2, s3, s4, rel, int2(cx - 1, cy + 1))
                   - load_dog(s0, s1, s2, s3, s4, rel, int2(cx + 1, cy - 1))
                   + load_dog(s0, s1, s2, s3, s4, rel, int2(cx - 1, cy - 1)))
                  * 0.25;
        float dxs = (load_dog(s0, s1, s2, s3, s4, rel + 1, int2(cx + 1, cy))
                   - load_dog(s0, s1, s2, s3, s4, rel + 1, int2(cx - 1, cy))
                   - load_dog(s0, s1, s2, s3, s4, rel - 1, int2(cx + 1, cy))
                   + load_dog(s0, s1, s2, s3, s4, rel - 1, int2(cx - 1, cy)))
                  * 0.25;
        float dys = (load_dog(s0, s1, s2, s3, s4, rel + 1, int2(cx, cy + 1))
                   - load_dog(s0, s1, s2, s3, s4, rel + 1, int2(cx, cy - 1))
                   - load_dog(s0, s1, s2, s3, s4, rel - 1, int2(cx, cy + 1))
                   + load_dog(s0, s1, s2, s3, s4, rel - 1, int2(cx, cy - 1)))
                  * 0.25;
        float det = det3(dxx, dxy, dxs,
                         dxy, dyy, dys,
                         dxs, dys, dss);
        if (det == 0.0 || !isfinite(det)) {
            return float4(0.0, 0.0, 0.0, -1.0);
        }
        float inv = 1.0 / det;
        // offset = -H^-1 grad, via the adjugate.
        xc = -inv * (grad.x * (dyy * dss - dys * dys)
                   + grad.y * (dxs * dys - dxy * dss)
                   + grad.z * (dxy * dys - dxs * dyy));
        xr = -inv * (grad.x * (dxs * dys - dxy * dss)
                   + grad.y * (dxx * dss - dxs * dxs)
                   + grad.z * (dxy * dxs - dxx * dys));
        xi = -inv * (grad.x * (dxy * dys - dxs * dyy)
                   + grad.y * (dxy * dxs - dxx * dys)
                   + grad.z * (dxx * dyy - dxy * dxy));
        if (abs(xc) < 0.5 && abs(xr) < 0.5 && abs(xi) < 0.5) {
            converged = true;
            break;
        }
        if (!isfinite(xc) || !isfinite(xr) || !isfinite(xi)) {
            return float4(0.0, 0.0, 0.0, -1.0);
        }
        cx += cv_round(xc);
        cy += cv_round(xr);
        cl += cv_round(xi);
        if (cl < 1 || cl > layers
            || cx < 5 || cx >= width - 5
            || cy < 5 || cy >= height - 5) {
            return float4(0.0, 0.0, 0.0, -1.0);
        }
    }
    if (!converged) {
        return float4(0.0, 0.0, 0.0, -1.0);
    }
    int rel = cl - layer + 2;
    float v = load_dog(s0, s1, s2, s3, s4, rel, int2(cx, cy));
    float dx = (load_dog(s0, s1, s2, s3, s4, rel, int2(cx + 1, cy))
              - load_dog(s0, s1, s2, s3, s4, rel, int2(cx - 1, cy)))
             * 0.5;
    float dy = (load_dog(s0, s1, s2, s3, s4, rel, int2(cx, cy + 1))
              - load_dog(s0, s1, s2, s3, s4, rel, int2(cx, cy - 1)))
             * 0.5;
    float ds = (load_dog(s0, s1, s2, s3, s4, rel + 1, int2(cx, cy))
              - load_dog(s0, s1, s2, s3, s4, rel - 1, int2(cx, cy)))
             * 0.5;
    float contr = v + 0.5 * (dx * xc + dy * xr + ds * xi);
    if (abs(contr) * float(layers) < contrast) {
        return float4(0.0, 0.0, 0.0, -1.0);
    }
    float dxx = load_dog(s0, s1, s2, s3, s4, rel, int2(cx + 1, cy))
              + load_dog(s0, s1, s2, s3, s4, rel, int2(cx - 1, cy))
              - 2.0 * v;
    float dyy = load_dog(s0, s1, s2, s3, s4, rel, int2(cx, cy + 1))
              + load_dog(s0, s1, s2, s3, s4, rel, int2(cx, cy - 1))
              - 2.0 * v;
    float dxy = (load_dog(s0, s1, s2, s3, s4, rel, int2(cx + 1, cy + 1))
               - load_dog(s0, s1, s2, s3, s4, rel, int2(cx - 1, cy + 1))
               - load_dog(s0, s1, s2, s3, s4, rel, int2(cx + 1, cy - 1))
               + load_dog(s0, s1, s2, s3, s4, rel, int2(cx - 1, cy - 1)))
              * 0.25;
    float tr = dxx + dyy;
    float det = dxx * dyy - dxy * dxy;
    if (det <= 0.0
        || tr * tr * edge >= (edge + 1.0) * (edge + 1.0) * det) {
        return float4(0.0, 0.0, 0.0, -1.0);
    }
    return float4(float(cx) + xc, float(cy) + xr,
                  float(cl) + xi, abs(contr));
}

float gradient_angle_deg(float dx, float dy) {
    float angle = atan2(dy, dx) * (180.0 / SIFT_PI);
    return angle < 0.0 ? angle + 360.0 : angle;
}

// One descriptor for orientation `angle_deg` (stored
// convention; rotation uses 360 - angle, as kornia).
// Writes 32 float4 at desc[base + 1 .. base + 33].
void compute_descriptor(Interpolated<float4> src, int width,
                        int height, int px, int py,
                        float sigma_oct, float angle_deg,
                        Scattered<float4> desc, uint base) {
    float ori = 360.0 - angle_deg;
    if (abs(ori - 360.0) < 1.1920929e-7) { ori = 0.0; }
    float rad = ori * (SIFT_PI / 180.0);
    float cos_t = cos(rad);
    float sin_t = sin(rad);
    float hist_width = 3.0 * sigma_oct;
    int radius = cv_round(hist_width * 1.41421356 * 2.5);
    cos_t /= hist_width;
    sin_t /= hist_width;

    // (4+2) x (4+2) x (8+2) histogram, folded at the end.
    float hist[360];
    for (int i = 0; i < 360; i++) { hist[i] = 0.0; }
    float exp_scale = -1.0 / 8.0;
    for (int i = -radius; i <= radius; i++) {
        int y = py + i;
        if (y <= 0 || y >= height - 1) { continue; }
        for (int j = -radius; j <= radius; j++) {
            int x = px + j;
            if (x <= 0 || x >= width - 1) { continue; }
            float c_rot = float(j) * cos_t - float(i) * sin_t;
            float r_rot = float(j) * sin_t + float(i) * cos_t;
            float rbin = r_rot + 1.5;
            float cbin = c_rot + 1.5;
            if (!(rbin > -1.0 && rbin < 4.0
                  && cbin > -1.0 && cbin < 4.0)) {
                continue;
            }
            float dx = load_plane(src, int2(x + 1, y))
                     - load_plane(src, int2(x - 1, y));
            float dy = load_plane(src, int2(x, y - 1))
                     - load_plane(src, int2(x, y + 1));
            float mag = sqrt(dx * dx + dy * dy);
            float ang = gradient_angle_deg(dx, dy);
            float weight = mag
                * exp((c_rot * c_rot + r_rot * r_rot) * exp_scale);
            float obin = (ang - ori) * (8.0 / 360.0);
            int r0 = int(floor(rbin));
            int c0 = int(floor(cbin));
            int o0 = int(floor(obin));
            float rf = rbin - float(r0);
            float cf = cbin - float(c0);
            float of = obin - float(o0);
            o0 = o0 < 0 ? o0 + 8 : (o0 >= 8 ? o0 - 8 : o0);
            for (int dr = 0; dr <= 1; dr++) {
                float wr = dr == 0 ? 1.0 - rf : rf;
                for (int dc = 0; dc <= 1; dc++) {
                    float wc = dc == 0 ? 1.0 - cf : cf;
                    for (int dob = 0; dob <= 1; dob++) {
                        float wo = dob == 0 ? 1.0 - of : of;
                        int idx = ((r0 + 1 + dr) * 6 + (c0 + 1 + dc)) * 10
                                + o0 + dob;
                        hist[idx] += weight * wr * wc * wo;
                    }
                }
            }
        }
    }

    float raw[128];
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            int idx = ((i + 1) * 6 + (j + 1)) * 10;
            hist[idx] += hist[idx + 8];
            for (int k = 0; k < 8; k++) {
                raw[(i * 4 + j) * 8 + k] = hist[idx + k];
            }
        }
    }
    float norm = 0.0;
    for (int i = 0; i < 128; i++) { norm += raw[i] * raw[i]; }
    float thr = sqrt(norm) * 0.2;
    float norm2 = 0.0;
    for (int i = 0; i < 128; i++) {
        raw[i] = min(raw[i], thr);
        norm2 += raw[i] * raw[i];
    }
    float scale = 512.0 / max(sqrt(norm2), 1.1920929e-7);
    for (int chunk = 0; chunk < 32; chunk++) {
        float4 packed;
        for (int lane = 0; lane < 4; lane++) {
            float v = float(cv_round(raw[chunk * 4 + lane] * scale));
            packed[lane] = clamp(v, 0.0, 255.0);
        }
        desc[base + 1u + uint(chunk)] = packed;
    }
}

[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_main(DirectSpatial<float> dst,
             Interpolated<float4> src0,
             Interpolated<float4> src1,
             Interpolated<float4> src2,
             Interpolated<float4> src3,
             Interpolated<float4> src4,
             Scattered<float4> points,
             Scattered<Interlocked<uint>> counter,
             Scattered<float4> desc,
             BufRO<float4> params,
             uint mode, ThreadId id) {
    float4 p0 = params[0];
    float4 p1 = params[1];
    uint width = uint(p0.x);
    uint height = uint(p0.y);

    if (mode == 3u) {
        // One thread per input keypoint; dispatch is
        // (count, 1), so only the id.y == 0 row works.
        if (id.y != 0u) { return; }
        uint index = id.x;
        uint count = uint(p0.z);
        if (index >= count) { return; }
        float4 kp = points[index];
        int px = cv_round(kp.x);
        int py = cv_round(kp.y);
        float sigma_oct = kp.z;
        int radius = cv_round(4.5 * sigma_oct);
        float sigma = 1.5 * sigma_oct;
        float exp_scale = -1.0 / (2.0 * sigma * sigma);
        float temphist[36];
        for (int i = 0; i < 36; i++) { temphist[i] = 0.0; }
        int y0 = max(py - radius, 1);
        int y1 = min(py + radius, int(height) - 2);
        int x0 = max(px - radius, 1);
        int x1 = min(px + radius, int(width) - 2);
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                float dx = load_plane(src0, int2(x + 1, y))
                         - load_plane(src0, int2(x - 1, y));
                float dy = load_plane(src0, int2(x, y - 1))
                         - load_plane(src0, int2(x, y + 1));
                float mag = sqrt(dx * dx + dy * dy);
                float ang = gradient_angle_deg(dx, dy);
                int bin = cv_round(ang * (36.0 / 360.0));
                bin = bin >= 36 ? bin - 36 : (bin < 0 ? bin + 36 : bin);
                int ddx = x - px;
                int ddy = y - py;
                float weight = exp(float(ddx * ddx + ddy * ddy)
                                   * exp_scale);
                temphist[bin] += weight * mag;
            }
        }
        float hist[36];
        float omax = 0.0;
        for (int i = 0; i < 36; i++) {
            float tn2 = temphist[(i + 34) % 36];
            float tn1 = temphist[(i + 35) % 36];
            float t0 = temphist[i];
            float t1 = temphist[(i + 1) % 36];
            float t2 = temphist[(i + 2) % 36];
            hist[i] = (tn2 + t2) * (1.0 / 16.0)
                    + (tn1 + t1) * (4.0 / 16.0)
                    + t0 * (6.0 / 16.0);
            omax = max(omax, hist[i]);
        }
        float mag_thr = omax * 0.8;
        uint slot = 0u;
        for (int j = 0; j < 36 && slot < 4u; j++) {
            int l = j > 0 ? j - 1 : 35;
            int r = j < 35 ? j + 1 : 0;
            if (hist[j] > hist[l] && hist[j] > hist[r]
                && hist[j] >= mag_thr) {
                float den = hist[l] - 2.0 * hist[j] + hist[r];
                float bin = float(j)
                    + 0.5 * (hist[l] - hist[r]) / den;
                bin = bin < 0.0 ? bin + 36.0
                    : (bin >= 36.0 ? bin - 36.0 : bin);
                float angle = 360.0 - (360.0 / 36.0) * bin;
                if (abs(angle - 360.0) < 1.1920929e-7) {
                    angle = 0.0;
                }
                uint base = (index * 4u + slot) * 33u;
                desc[base] = float4(angle, 1.0, 0.0, 0.0);
                compute_descriptor(src0, int(width), int(height),
                                   px, py, sigma_oct, angle,
                                   desc, base);
                slot++;
            }
        }
        for (; slot < 4u; slot++) {
            uint base = (index * 4u + slot) * 33u;
            desc[base] = float4(0.0, 0.0, 0.0, 0.0);
        }
        return;
    }

    if (id.x >= width || id.y >= height) { return; }
    int2 p = int2(id.xy);

    if (mode == 0u) {
        dst[id.xy] = load_plane(src0, p) - load_plane(src1, p);
        return;
    }
    if (mode == 1u) {
        dst[id.xy] = load_plane(src0, p * 2);
        return;
    }

    // Mode 2: extrema in src2 (DoG layer p0.w).
    if (p.x < 5 || p.y < 5
        || p.x >= int(width) - 5 || p.y >= int(height) - 5) {
        return;
    }
    float val = load_plane(src2, p);
    if (!(abs(val) > p1.x)) { return; }
    bool positive = val > 0.0;
    for (int rel = 1; rel <= 3; rel++) {
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                if (rel == 2 && dx == 0 && dy == 0) { continue; }
                float n = load_dog(src0, src1, src2, src3, src4,
                                   rel, p + int2(dx, dy));
                bool keeps = positive ? val >= n : val <= n;
                if (!keeps) { return; }
            }
        }
    }
    float4 refined = refine_extremum(
        src0, src1, src2, src3, src4, p.x, p.y,
        int(p0.w), int(p1.w), int(width), int(height),
        p1.y, p1.z);
    if (refined.w < 0.0) { return; }
    uint slot = InterlockedAdd(counter[0], 1u);
    if (slot < uint(p0.z)) {
        points[slot] = refined;
    }
}
