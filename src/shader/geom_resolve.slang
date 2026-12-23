import ngpu_std;

// Weighted-blended OIT resolve over the working buffer.
[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_main(DirectSpatial<float4> dst, Interpolated<float4> accum,
             Interpolated<float4> reveal,
             uint width, uint height, ThreadId id) {
    if (id.x >= width || id.y >= height) { return; }
    float4 acc = accum.Load(int3(int(id.x), int(id.y), 0));
    float revealage = reveal.Load(int3(int(id.x), int(id.y), 0)).r;
    float4 base = dst[id.xy];
    if (acc.a <= 1e-6) { return; }
    float3 avg = acc.rgb / max(acc.a, 1e-6);
    float3 rgb = avg * (1.0 - revealage) + base.rgb * revealage;
    float alpha = (1.0 - revealage) + base.a * revealage;
    dst[id.xy] = float4(rgb, alpha);
}
