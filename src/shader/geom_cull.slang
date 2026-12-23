// Frustum (viewport) culling + compaction.
[ngpu_compute]
[numthreads(64, 1, 1)]
void cs_main(Scattered<float4> instances, Scattered<uint> visible,
             Scattered<Interlocked<uint>> counter,
             uint count, uint width, uint height, ThreadId id) {
    if (id.x >= count) { return; }
    float2 center = instances[id.x * 5u].xy;
    float r = instance_radius(instances, id.x);
    if (center.x + r < 0.0 || center.y + r < 0.0
        || center.x - r > float(width) || center.y - r > float(height)) {
        return;
    }
    uint slot = InterlockedAdd(counter[0], 1u);
    visible[slot] = id.x;
}
