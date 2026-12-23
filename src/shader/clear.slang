import ngpu_std;

// Working buffer clear: transparent black in linear space.
[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_main(DirectSpatial<float4> output, uint width, uint height, ThreadId id) {
    if (id.x >= width || id.y >= height) {
        return;
    }
    output[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
}
