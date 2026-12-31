import ngpu_std;

// Computer-vision pyramidal Lucas-Kanade point tracking (slice 3):
// one thread per point, one pyramid level per dispatch. The host
// dispatches from the coarsest level down to level 0; the state
// buffer carries the current guess (in the current level's
// coordinates), the status, and the final mean absolute patch
// error between dispatches. Only the point list crosses back to
// the CPU, never an image.
//
// Per level this is forward-additive Gauss-Newton on the previous
// image's gradients, as in kornia-imgproc's optical_flow_pyr_lk:
// normalized Scharr gradients (3/32, 10/32), structure tensor
// summed over the (2*radius+1)^2 window, a track is lost when
// the determinant vanishes or the minimum eigenvalue normalized
// by the window pixel count falls below the threshold, and
// iterations stop when the update is below epsilon. Sampling is
// bilinear with clamped edges (kornia's default border mode).
// Adapted from kornia-rs (https://github.com/kornia/kornia-rs),
// licensed under the Apache License, Version 2.0, rewritten in
// Slang compute for ephekta's texture types; the window radius
// is capped at 10 (the 21x21 window kornia supports) so the
// patch fits in thread-local arrays.

static const int MAX_RADIUS = 10;
static const int MAX_WINDOW = 21 * 21;

// Bilinear sample with clamped edges. Pixel centers sit at
// integer coordinates, matching the point coordinates.
float sample_bilinear(Interpolated<float4> src, float2 p, uint2 size) {
    float2 c = clamp(p, float2(0.0), float2(size) - 1.0);
    int2 base = int2(floor(c));
    float2 f = c - float2(base);
    int2 hi = min(base + 1, int2(size) - 1);
    float a = src.Load(int3(base, 0)).r;
    float b = src.Load(int3(int2(hi.x, base.y), 0)).r;
    float d = src.Load(int3(int2(base.x, hi.y), 0)).r;
    float e = src.Load(int3(hi, 0)).r;
    return lerp(lerp(a, b, f.x), lerp(d, e, f.x), f.y);
}

// Normalized Scharr gradient at a fractional position: the
// 3x3 stencil taps are bilinear samples of the previous image.
float2 scharr_at(Interpolated<float4> src, float2 p, uint2 size) {
    float v11 = sample_bilinear(src, p + float2(-1.0, -1.0), size);
    float v12 = sample_bilinear(src, p + float2(0.0, -1.0), size);
    float v13 = sample_bilinear(src, p + float2(1.0, -1.0), size);
    float v21 = sample_bilinear(src, p + float2(-1.0, 0.0), size);
    float v23 = sample_bilinear(src, p + float2(1.0, 0.0), size);
    float v31 = sample_bilinear(src, p + float2(-1.0, 1.0), size);
    float v32 = sample_bilinear(src, p + float2(0.0, 1.0), size);
    float v33 = sample_bilinear(src, p + float2(1.0, 1.0), size);
    float dx = ((v13 + v33) * 0.09375 + v23 * 0.3125)
             - ((v11 + v31) * 0.09375 + v21 * 0.3125);
    float dy = ((v31 + v33) * 0.09375 + v32 * 0.3125)
             - ((v11 + v13) * 0.09375 + v12 * 0.3125);
    return float2(dx, dy);
}

[ngpu_compute]
[numthreads(64, 1, 1)]
void cs_main(Interpolated<float4> prev, Interpolated<float4> next,
             BufRO<float4> points, Scattered<float4> state,
             uint width, uint height, uint count, uint level_flags,
             uint radius, uint iterations, uint epsilon_bits,
             uint min_eigen_bits, ThreadId id) {
    // level_flags packs the pyramid level in the low byte and
    // the double-the-guess flag above it (push words are capped
    // at eight).
    uint level = level_flags & 0xffu;
    uint scale_guess = level_flags >> 8;
    if (id.x >= count) { return; }
    uint2 size = uint2(width, height);
    float4 st = state[id.x];
    float2 guess = st.xy;
    if (scale_guess != 0u) { guess *= 2.0; }
    bool alive = st.z > 0.5;
    float error = st.w;

    float scale = 1.0 / float(1u << level);
    float2 center = points[id.x].xy * scale;
    int r = int(radius);
    float window_pixels = float((2 * r + 1) * (2 * r + 1));

    if (alive) {
        if (center.x < 0.0 || center.y < 0.0
            || center.x >= float(width) || center.y >= float(height)
            || guess.x < 0.0 || guess.y < 0.0
            || guess.x >= float(width) || guess.y >= float(height)) {
            alive = false;
        }
    }

    if (alive) {
        // Previous patch, its gradients, and the structure tensor.
        float patch[MAX_WINDOW];
        float grad_x[MAX_WINDOW];
        float grad_y[MAX_WINDOW];
        float a = 0.0;
        float b = 0.0;
        float c = 0.0;
        int idx = 0;
        for (int wy = -r; wy <= r; wy++) {
            for (int wx = -r; wx <= r; wx++) {
                float2 p = center + float2(float(wx), float(wy));
                patch[idx] = sample_bilinear(prev, p, size);
                float2 g = scharr_at(prev, p, size);
                grad_x[idx] = g.x;
                grad_y[idx] = g.y;
                a += g.x * g.x;
                b += g.x * g.y;
                c += g.y * g.y;
                idx++;
            }
        }
        float det = a * c - b * b;
        float trace = a + c;
        float delta = a - c;
        float lambda_min = (trace - sqrt(delta * delta + 4.0 * b * b))
                         * 0.5;
        if (abs(det) < 1e-7
            || lambda_min / window_pixels < asfloat(min_eigen_bits)) {
            alive = false;
        } else {
            float inv_det = 1.0 / det;
            float epsilon = asfloat(epsilon_bits);
            for (uint iter = 0u; iter < iterations; iter++) {
                float d = 0.0;
                float e = 0.0;
                idx = 0;
                for (int wy = -r; wy <= r; wy++) {
                    for (int wx = -r; wx <= r; wx++) {
                        float2 p = guess + float2(float(wx), float(wy));
                        float it = sample_bilinear(next, p, size)
                                 - patch[idx];
                        d -= grad_x[idx] * it;
                        e -= grad_y[idx] * it;
                        idx++;
                    }
                }
                float2 step = float2(c * d - b * e, a * e - b * d)
                            * inv_det;
                guess += step;
                if (length(step) < epsilon) { break; }
                if (guess.x < 0.0 || guess.y < 0.0
                    || guess.x >= float(width)
                    || guess.y >= float(height)) {
                    alive = false;
                    break;
                }
            }
            if (alive && level == 0u) {
                float sum = 0.0;
                idx = 0;
                for (int wy = -r; wy <= r; wy++) {
                    for (int wx = -r; wx <= r; wx++) {
                        float2 p = guess + float2(float(wx), float(wy));
                        sum += abs(sample_bilinear(next, p, size)
                                   - patch[idx]);
                        idx++;
                    }
                }
                error = sum / window_pixels;
            }
        }
    }

    state[id.x] = float4(guess, alive ? 1.0 : 0.0, error);
}
