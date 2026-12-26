import ngpu_std;

// Working buffer to output: tone map + encode.
// output: 0=sRGB, 1=PQ, 2=HLG, 3=linear, 4=BT.709, 5=sRGB limited,
// 6=BT.709 limited; tonemap: 0=ACES, 1=AgX, 2=none.
// Limited outputs scale RGB into 16..=235 of 8-bit; alpha is untouched.
// working: 0=linear709, 1=linear2020. Working 1.0 = 1000 nits for PQ.

float3 to_709(float3 rgb, uint working) {
    if (working == 0u) { return rgb; }
    return ngpu_bt2020_to_bt709(rgb);
}

float3 to_2020(float3 rgb, uint working) {
    if (working == 1u) { return rgb; }
    float3x3 m = float3x3(
        0.6274, 0.3293, 0.0433,
        0.0691, 0.9195, 0.0114,
        0.0164, 0.0880, 0.8956);
    return mul(m, rgb);
}

float3 tone_map(float3 rgb, uint tonemap) {
    if (tonemap == 2u) { return rgb; }
    if (tonemap == 0u) {
        float3x3 in_m = float3x3(
            0.59719, 0.35458, 0.04823,
            0.07600, 0.90834, 0.01566,
            0.02840, 0.13383, 0.83777);
        float3 x = max(mul(in_m, rgb), 0.0);
        float3 y = (x * (x + 0.0245786) - 0.000090537)
            / (x * (0.983729 * x + 0.4329510) + 0.238081);
        float3x3 out_m = float3x3(
            1.60475, -0.53108, -0.07367,
            -0.10208, 1.10813, -0.00605,
            -0.00327, -0.07276, 1.07602);
        return mul(out_m, y);
    }
    float3x3 in_m = float3x3(
        0.84247906, 0.0784336, 0.07922375,
        0.04232824, 0.87846864, 0.07916699,
        0.04237565, 0.0784336, 0.87914297);
    float3 x = mul(in_m, rgb);
    float3 t = clamp((log2(max(x, 1e-10)) + 12.47393) / 16.499999, 0.0, 1.0);
    float3 t2 = t * t;
    float3 t4 = t2 * t2;
    float3 y = 15.5 * t4 * t2 - 40.14 * t4 * t + 31.96 * t4
        - 6.868 * t2 * t + 0.4298 * t2 + 0.1191 * t - 0.00232;
    float3x3 out_m = float3x3(
        1.196879, -0.09802088, -0.09902974,
        -0.05289685, 1.151904, -0.09896118,
        -0.052971635, -0.09802088, 1.151992);
    return mul(out_m, y);
}

[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_main(DirectSpatial<float4> dst, Interpolated<float4> src,
             uint width, uint height, uint output, uint tonemap, uint working,
             ThreadId id) {
    if (id.x >= width || id.y >= height) { return; }
    float4 texel = src.Load(int3(int(id.x), int(id.y), 0));
    float3 rgb = texel.rgb;
    if (output == 0u || output == 4u || output == 5u || output == 6u) {
        float3 mapped = clamp(tone_map(to_709(rgb, working), tonemap), 0.0, 1.0);
        if (output == 4u || output == 6u) {
            // BT.709 OETF.
            float3 low = mapped * 4.5;
            float3 high = 1.099 * pow(mapped, float3(0.45)) - 0.099;
            rgb = select(mapped < 0.018, low, high);
        } else {
            float3 low = mapped * 12.92;
            float3 high = 1.055 * pow(mapped, float3(1.0 / 2.4)) - 0.055;
            rgb = select(mapped <= 0.0031308, low, high);
        }
        if (output == 5u || output == 6u) {
            rgb = (16.0 + 219.0 * rgb) / 255.0;
        }
    } else if (output == 1u) {
        float3 mapped = max(tone_map(to_2020(rgb, working), tonemap), 0.0);
        float3 y = pow(mapped * 0.1, float3(0.15930176));
        rgb = pow((0.8359375 + 18.8515625 * y) / (1.0 + 18.6875 * y), float3(78.84375));
    } else if (output == 2u) {
        float3 mapped = max(tone_map(to_2020(rgb, working), tonemap), 0.0);
        float3 low = sqrt(3.0 * mapped);
        float3 high = 0.17883277 * log(max(12.0 * mapped - 0.28466892, 1e-10)) + 0.55991073;
        rgb = select(mapped <= 1.0 / 12.0, low, high);
    }
    dst[id.xy] = float4(rgb, texel.a);
}
