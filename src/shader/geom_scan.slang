groupshared uint partial[256];

// Exclusive prefix sum over tiles; zeroes tile_count for bin_fill cursors.
[ngpu_compute]
[numthreads(256, 1, 1)]
void cs_main(Scattered<Interlocked<uint>> tile_count, Scattered<uint> tile_start,
             uint tiles, GroupThreadId gt) {
    uint t = gt.x;
    uint chunk = (tiles + 255u) / 256u;
    uint s = min(t * chunk, tiles);
    uint e = min(s + chunk, tiles);
    uint sum = 0u;
    for (uint k = s; k < e; k++) { sum += InterlockedLoad(tile_count[k]); }
    partial[t] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint off = 1u; off < 256u; off = off << 1u) {
        uint v = partial[t];
        if (t >= off) { v += partial[t - off]; }
        GroupMemoryBarrierWithGroupSync();
        partial[t] = v;
        GroupMemoryBarrierWithGroupSync();
    }
    uint run = partial[t] - sum;
    for (uint k = s; k < e; k++) {
        uint c = InterlockedLoad(tile_count[k]);
        tile_start[k] = run;
        run += c;
        InterlockedStore(tile_count[k], 0u);
    }
}
