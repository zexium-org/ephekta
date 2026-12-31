import ngpu_std;

// Computer-vision SIFT descriptor matching (slice 7):
// brute-force nearest neighbour over 128-element
// descriptors, one thread per query descriptor. Each
// thread scans every train descriptor and records the
// best and second-best squared L2 distances; the host
// applies Lowe's ratio test (and the cross-check, from a
// second dispatch with query/train swapped), exactly as
// kornia-imgproc's sift matcher splits the work. Ties keep
// the lowest train index, matching a sequential scan.
//
// Descriptors are 32 float4 per entry. Output is one
// float4 per query: (best train index or -1, best squared
// distance, second squared distance, 0). Push words:
// query count, train count.
//
// Adapted from kornia-rs (https://github.com/kornia/kornia-rs),
// licensed under the Apache License, Version 2.0, rewritten in
// Slang compute for ephekta's texture types.

[ngpu_compute]
[numthreads(64, 1, 1)]
void cs_main(BufRO<float4> query, BufRO<float4> train,
             Scattered<float4> output,
             uint query_count, uint train_count,
             ThreadId id) {
    if (id.x >= query_count) { return; }
    float best = 3.4028235e38;
    float second = 3.4028235e38;
    float best_index = -1.0;
    for (uint t = 0u; t < train_count; t++) {
        float dist = 0.0;
        for (uint chunk = 0u; chunk < 32u; chunk++) {
            float4 d = query[id.x * 32u + chunk]
                     - train[t * 32u + chunk];
            dist += dot(d, d);
        }
        if (dist < best) {
            second = best;
            best = dist;
            best_index = float(t);
        } else if (dist < second) {
            second = dist;
        }
    }
    output[id.x] = float4(best_index, best, second, 0.0);
}
