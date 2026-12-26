import ngpu_std;

// Working buffer to one planar encoder plane (NV12 / YUV420P / P010).
// One dispatch per plane; chroma planes are half resolution and each
// chroma texel bilinearly samples the full-resolution chroma at its
// sited center (the same kernel the composite pass uses to upsample,
// so a planar round trip is consistent).
// params: [dst_width, dst_height, src_width, src_height, mode, matrix,
//          range, transfer, primaries, working, tonemap, siting, bits]
// mode: 0=Y 8-bit, 1=UV interleaved 8-bit, 2=U 8-bit, 3=V 8-bit,
//       4=Y P010 packed bytes (Rg8), 5=UV P010 packed bytes (Rgba8),
//       6=Y P010 16-bit view (R16), 7=UV P010 16-bit view (Rg16)
// matrix: 0=BT601, 1=BT709, 2=BT2020Ncl (Identity is rejected host-side)
// range: 0=limited, 1=full; transfer: 1=BT709, 2=sRGB, 3=PQ, 4=HLG
// primaries: 0=BT601, 1=BT709, 2=BT2020, 3=sRGB; working: 0=709, 1=2020
// tonemap: 0=ACES, 1=AgX, 2=none; siting: H.273 chroma_sample_loc_type
// Working 1.0 = 1000 nits for PQ, scene white for HLG.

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

// Linear working-space RGB to linear RGB in the output primaries
// (inverse of the composite pass's convert_primaries).
float3 from_working(float3 rgb, uint primaries, uint working) {
    bool from2020 = working == 1u;
    if ((primaries == 1u || primaries == 3u) && !from2020) { return rgb; }
    if (primaries == 2u && from2020) { return rgb; }
    if (primaries == 2u) {
        float3x3 m = float3x3(
            0.6274, 0.3293, 0.0433,
            0.0691, 0.9195, 0.0114,
            0.0164, 0.0880, 0.8956);
        return mul(m, rgb);
    }
    if (from2020) {
        rgb = ngpu_bt2020_to_bt709(rgb);
    }
    if (primaries == 1u || primaries == 3u) { return rgb; }
    // BT.709 to BT.601 (inverse of the SMPTE-C approximation).
    float3x3 m = float3x3(
        1.0652, -0.0554, -0.0098,
        -0.0197, 1.0364, -0.0167,
        0.0016, 0.0044, 0.9939);
    return mul(m, rgb);
}

// Linear to nonlinear per transfer (inverse of composite to_linear).
float3 from_linear(float3 v, uint transfer) {
    if (transfer == 1u) {
        float3 low = v * 4.5;
        float3 high = 1.099 * pow(max(v, 0.0), float3(0.45)) - 0.099;
        return select(v < 0.018, low, high);
    }
    if (transfer == 2u) {
        float3 low = v * 12.92;
        float3 high = 1.055 * pow(max(v, 0.0), float3(1.0 / 2.4)) - 0.055;
        return select(v <= 0.0031308, low, high);
    }
    if (transfer == 3u) {
        float3 y = pow(max(v, 0.0) * 0.1, float3(0.15930176));
        return pow((0.8359375 + 18.8515625 * y) / (1.0 + 18.6875 * y),
                   float3(78.84375));
    }
    float3 low = sqrt(3.0 * max(v, 0.0));
    float3 high = 0.17883277 * log(max(12.0 * v - 0.28466892, 1e-10))
        + 0.55991073;
    return select(v <= 1.0 / 12.0, low, high);
}

// One working texel to (Y, Cb, Cr) code ratios in [0, 1].
float3 working_to_ycbcr(float3 rgb, uint matrix, uint range, uint transfer,
                        uint primaries, uint working, uint tonemap,
                        uint bits) {
    float3 mapped = tone_map(from_working(rgb, primaries, working), tonemap);
    float3 nl = clamp(from_linear(mapped, transfer), 0.0, 1.0);
    float kr = 0.2126;
    float kb = 0.0722;
    if (matrix == 0u) { kr = 0.299; kb = 0.114; }
    if (matrix == 2u) { kr = 0.2627; kb = 0.0593; }
    float y = kr * nl.x + (1.0 - kr - kb) * nl.y + kb * nl.z;
    float cb = (nl.z - y) / (2.0 * (1.0 - kb));
    float cr = (nl.x - y) / (2.0 * (1.0 - kr));
    if (range == 1u) {
        return clamp(float3(y, cb + 0.5, cr + 0.5), 0.0, 1.0);
    }
    float scale = float((1u << bits) - 1u);
    float shift = float(1u << (bits - 8u));
    float3 code = float3(16.0 * shift + 219.0 * shift * y,
                         128.0 * shift + 224.0 * shift * cb,
                         128.0 * shift + 224.0 * shift * cr);
    return clamp(code / scale, 0.0, 1.0);
}

float2 chroma_offset(uint siting) {
    if (siting == 1u) { return float2(1.0, 1.0); }
    if (siting == 2u) { return float2(0.5, 0.5); }
    if (siting == 3u) { return float2(1.0, 0.5); }
    if (siting == 4u) { return float2(0.5, 1.5); }
    if (siting == 5u) { return float2(1.0, 1.5); }
    return float2(0.5, 1.0);
}

// P010: 10-bit code in the top bits of a 16-bit LE word, held as
// packed bytes. Returns the (lo, hi) byte ratios for an Rg8/Rgba8
// store (unorm store rounds ratio * 255 back to the byte).
float2 pack_p010(float ratio) {
    float code = floor(clamp(ratio, 0.0, 1.0) * 1023.0 + 0.5);
    float raw = code * 64.0;
    float hi = floor(raw / 256.0);
    float lo = raw - hi * 256.0;
    return float2(lo, hi) / 255.0;
}

// P010 into a true 16-bit unorm view: stored value is
// (code10 << 6) / 65535.
float pack_p010_unorm(float ratio) {
    float code = floor(clamp(ratio, 0.0, 1.0) * 1023.0 + 0.5);
    return code * 64.0 / 65535.0;
}

[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_main(DirectSpatial<float4> dst,
             Interpolated<float4> src,
             BufRO<uint> params,
             ThreadId id) {
    uint dst_width = params[0];
    uint dst_height = params[1];
    int2 src_size = int2(int(params[2]), int(params[3]));
    uint mode = params[4];
    if (id.x >= dst_width || id.y >= dst_height) { return; }
    bool luma = mode == 0u || mode == 4u || mode == 6u;
    // Sample position in luma pixels (texel centers at half-integers):
    // the pixel itself for luma, the sited chroma center for chroma.
    float2 pos = luma
        ? float2(float(id.x) + 0.5, float(id.y) + 0.5)
        : float2(float(id.x) * 2.0, float(id.y) * 2.0)
            + chroma_offset(params[11]);
    // Bilinear taps around pos, clamped at the edges. For luma the
    // position is a texel center, so this reduces to that texel.
    float2 base = floor(pos - 0.5) + 0.5;
    float2 frac = pos - base;
    int2 p = int2(base - 0.5);
    float3 ycbcr = float3(0.0, 0.0, 0.0);
    for (int dy = 0; dy < 2; dy++) {
        for (int dx = 0; dx < 2; dx++) {
            int2 tap = clamp(p + int2(dx, dy), int2(0, 0), src_size - int2(1, 1));
            float w = (dx == 0 ? 1.0 - frac.x : frac.x)
                * (dy == 0 ? 1.0 - frac.y : frac.y);
            float3 rgb = src.Load(int3(tap.x, tap.y, 0)).rgb;
            ycbcr += w * working_to_ycbcr(rgb, params[5], params[6],
                                          params[7], params[8], params[9],
                                          params[10], params[12]);
        }
    }
    float4 out = float4(0.0, 0.0, 0.0, 1.0);
    if (mode == 0u) {
        out = float4(ycbcr.x, 0.0, 0.0, 1.0);
    } else if (mode == 1u) {
        out = float4(ycbcr.y, ycbcr.z, 0.0, 1.0);
    } else if (mode == 2u) {
        out = float4(ycbcr.y, 0.0, 0.0, 1.0);
    } else if (mode == 3u) {
        out = float4(ycbcr.z, 0.0, 0.0, 1.0);
    } else if (mode == 4u) {
        out = float4(pack_p010(ycbcr.x), 0.0, 1.0);
    } else if (mode == 5u) {
        out = float4(pack_p010(ycbcr.y), pack_p010(ycbcr.z));
    } else if (mode == 6u) {
        out = float4(pack_p010_unorm(ycbcr.x), 0.0, 0.0, 1.0);
    } else {
        out = float4(pack_p010_unorm(ycbcr.y),
                     pack_p010_unorm(ycbcr.z), 0.0, 1.0);
    }
    dst[id.xy] = out;
}
