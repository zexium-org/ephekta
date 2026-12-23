import ngpu_std;

// Readback: linear RGBA16F texels to a tightly packed float4 buffer.
[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_main(Interpolated<float4> source, Scattered<float4> output,
             uint width, uint height, ThreadId id) {
    if (id.x >= width || id.y >= height) {
        return;
    }
    output[id.y * width + id.x] = source.Load(int3(int(id.x), int(id.y), 0));
}
