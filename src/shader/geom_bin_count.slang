[ngpu_compute]
[numthreads(64, 1, 1)]
void cs_main(Scattered<float4> instances, Scattered<uint> visible,
             Scattered<Interlocked<uint>> counter,
             Scattered<Interlocked<uint>> tile_count,
             uint count, uint width, uint height, ThreadId id) {
    if (id.x >= count || id.x >= InterlockedLoad(counter[0])) { return; }
    uint i = visible[id.x];
    int2 lo;
    int2 hi;
    tile_range(instances, i, width, height, lo, hi);
    uint tiles_x = width / TILE + 1u;
    for (int ty = lo.y; ty <= hi.y; ty++) {
        for (int tx = lo.x; tx <= hi.x; tx++) {
            InterlockedAdd(tile_count[uint(ty) * tiles_x + uint(tx)], 1u);
        }
    }
}
