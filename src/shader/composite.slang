import ngpu_std;

// Composite one layer over the linear working buffer.
// mode: 0=RGBA, 1=NV12, 2=YUV420P, 3=P010 (packed upload bytes),
//       4=P010 (imported R16/Rg16 views) (planes via ngpu video layout)
// matrix: 0=BT601, 1=BT709, 2=BT2020Ncl, 3=Identity
// range: 0=limited, 1=full; transfer: 0=linear, 1=BT709, 2=sRGB, 3=PQ, 4=HLG
// primaries: 0=BT601, 1=BT709, 2=BT2020, 3=sRGB; working: 0=709, 1=2020
// blend: 0=normal 1=add 2=screen 3=multiply 4=overlay 5=lighten 6=darken
//        7=alpha mask 8=luma mask 9=difference 10=exclusion
// Layer parameters arrive in a params buffer, not push-constant user
// words: 26 words exceed ngpu's 8-word user slot limit.
// params: [width, height, src_width, src_height, mode, matrix, range,
//          transfer, primaries, working, blend, opacity bits, tx bits,
//          ty bits, sx bits, sy bits, rotation bits, anchor x/y bits,
//          crop origin x/y bits, crop size x/y bits, chroma siting,
//          dispatch origin x, dispatch origin y]
// The dispatch covers only the transformed crop rectangle's AABB;
// the origin offsets thread ids back to frame pixels.
// chroma siting: H.273 chroma_sample_loc_type 0=left 1=center
//        2=top-left 3=top 4=bottom-left 5=bottom (4:2:0 modes)
// Placement is in actual pixels: the (cropped) source at scale 1
// occupies crop-size frame pixels, anchored at `anchor` (cropped-layer
// pixels) landing on translate; rotation is about the anchor and a
// negative scale flips about it.

float4 load_clamped(Interpolated<float4> tex, int2 p, int2 size) {
    int2 c = clamp(p, int2(0, 0), size - int2(1, 1));
    return tex.Load(int3(c.x, c.y, 0));
}

// Offset of the chroma sample center from the top-left corner of
// its 2x2 luma block, in luma pixels (mirrors ChromaSiting::offset).
float2 chroma_offset(uint siting) {
    if (siting == 1u) { return float2(1.0, 1.0); }
    if (siting == 2u) { return float2(0.5, 0.5); }
    if (siting == 3u) { return float2(1.0, 0.5); }
    if (siting == 4u) { return float2(0.5, 1.5); }
    if (siting == 5u) { return float2(1.0, 1.5); }
    return float2(0.5, 1.0);
}

// Luma-space position to chroma-plane position (texel centers at
// half-integers, as sample_bilinear expects): chroma texel i is
// centered at luma 2i + offset.
float2 chroma_pos(float2 src_pos, uint siting) {
    return (src_pos - chroma_offset(siting)) * 0.5 + 0.5;
}

float4 sample_bilinear(Interpolated<float4> tex, float2 pos, int2 size) {
    float2 base = floor(pos - 0.5) + 0.5;
    float2 frac = pos - base;
    int2 p = int2(base - 0.5);
    float4 a = load_clamped(tex, p, size);
    float4 b = load_clamped(tex, p + int2(1, 0), size);
    float4 c = load_clamped(tex, p + int2(0, 1), size);
    float4 d = load_clamped(tex, p + int2(1, 1), size);
    return lerp(lerp(a, b, frac.x), lerp(c, d, frac.x), frac.y);
}

float3 to_linear(float3 v, uint transfer) {
    if (transfer == 0u) { return v; }
    if (transfer == 1u) { return ngpu_bt709_to_linear(v); }
    if (transfer == 2u) {
        float3 low = v / 12.92;
        float3 high = pow(max((v + 0.055) / 1.055, 0.0), float3(2.4));
        return select(v <= 0.04045, low, high);
    }
    if (transfer == 3u) { return ngpu_pq_to_linear(v); }
    return ngpu_hlg_to_linear(v);
}

float3 convert_primaries(float3 rgb, uint primaries, uint working) {
    bool to2020 = working == 1u;
    if ((primaries == 1u || primaries == 3u) && !to2020) { return rgb; }
    if (primaries == 2u && to2020) { return rgb; }
    if (primaries == 2u) { return ngpu_bt2020_to_bt709(rgb); }
    if (primaries == 0u) {
        float3x3 m = float3x3(
            0.9397, 0.0502, 0.0101,
            0.0178, 0.9658, 0.0164,
            -0.0016, -0.0044, 1.0060);
        rgb = mul(m, rgb);
        if (!to2020) { return rgb; }
    }
    float3x3 m = float3x3(
        0.6274, 0.3293, 0.0433,
        0.0691, 0.9195, 0.0114,
        0.0164, 0.0880, 0.8956);
    return mul(m, rgb);
}

float3 yuv_to_working(float3 yuv, uint matrix, uint range, uint transfer,
                      uint primaries, uint working, uint bits) {
    float3 ycc;
    if (range == 0u) {
        ycc = ngpu_limited_range_to_ycbcr(yuv, bits);
    } else {
        ycc = float3(yuv.x, yuv.y - 0.5, yuv.z - 0.5);
    }
    float kr = 0.2126;
    float kb = 0.0722;
    if (matrix == 0u) { kr = 0.299; kb = 0.114; }
    if (matrix == 2u) { kr = 0.2627; kb = 0.0593; }
    float3 rgb = ngpu_ycbcr_to_rgb(ycc, kr, kb);
    return convert_primaries(to_linear(rgb, transfer), primaries, working);
}

float blend_channel(float d, float s, uint blend) {
    if (blend == 1u) { return d + s; }
    if (blend == 2u) { return 1.0 - (1.0 - d) * (1.0 - s); }
    if (blend == 3u) { return d * s; }
    if (blend == 4u) {
        return d < 0.5 ? 2.0 * d * s : 1.0 - 2.0 * (1.0 - d) * (1.0 - s);
    }
    if (blend == 5u) { return max(d, s); }
    if (blend == 6u) { return min(d, s); }
    if (blend == 9u) { return abs(d - s); }
    if (blend == 10u) { return d + s - 2.0 * d * s; }
    return s;
}

[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_main(DirectSpatial<float4> dst,
             Interpolated<float4> plane0,
             Interpolated<float4> plane1,
             Interpolated<float4> plane2,
             BufRO<uint> params,
             ThreadId id) {
    uint width = params[0];
    uint height = params[1];
    uint src_width = params[2];
    uint src_height = params[3];
    uint mode = params[4];
    uint matrix = params[5];
    uint range = params[6];
    uint transfer = params[7];
    uint primaries = params[8];
    uint working = params[9];
    uint blend = params[10];
    float opacity = asfloat(params[11]);
    float tx = asfloat(params[12]);
    float ty = asfloat(params[13]);
    float sx = asfloat(params[14]);
    float sy = asfloat(params[15]);
    float rotation = asfloat(params[16]);
    float2 anchor = float2(asfloat(params[17]), asfloat(params[18]));
    float2 crop_origin = float2(asfloat(params[19]), asfloat(params[20]));
    float2 crop_size = float2(asfloat(params[21]), asfloat(params[22]));
    uint siting = params[23];
    uint2 pix = id.xy + uint2(params[24], params[25]);
    if (pix.x >= width || pix.y >= height) { return; }
    // Inverse transform: destination pixel center to cropped-layer
    // space (actual pixels, not normalized to the frame).
    float2 p = float2(float(pix.x) + 0.5, float(pix.y) + 0.5) - float2(tx, ty);
    float c = cos(-rotation);
    float s = sin(-rotation);
    p = anchor + float2(c * p.x - s * p.y, s * p.x + c * p.y) / float2(sx, sy);
    if (p.x < 0.0 || p.y < 0.0 || p.x >= crop_size.x || p.y >= crop_size.y) {
        return;
    }
    float2 src_pos = crop_origin + p;
    // Bilinear taps must not bleed past the crop edge.
    float2 sample_pos = clamp(src_pos, crop_origin + 0.5,
                              crop_origin + crop_size - 0.5);
    int2 src_size = int2(int(src_width), int(src_height));
    int2 half_size = max(src_size / 2, int2(1, 1));

    float4 src;
    if (mode == 0u) {
        float4 texel = sample_bilinear(plane0, sample_pos, src_size);
        float3 rgb = convert_primaries(to_linear(texel.rgb, transfer), primaries, working);
        src = float4(rgb, texel.a);
    } else {
        float3 yuv;
        uint bits = 8u;
        if (mode == 1u) {
            float y = sample_bilinear(plane0, sample_pos, src_size).x;
            float2 uv = sample_bilinear(plane1, chroma_pos(sample_pos, siting),
                                        half_size).xy;
            yuv = float3(y, uv.x, uv.y);
        } else if (mode == 2u) {
            float y = sample_bilinear(plane0, sample_pos, src_size).x;
            float2 cpos = chroma_pos(sample_pos, siting);
            float u = sample_bilinear(plane1, cpos, half_size).x;
            float v = sample_bilinear(plane2, cpos, half_size).x;
            yuv = float3(y, u, v);
        } else if (mode == 4u) {
            bits = 10u;
            // Unorm16 with the code in the top 10 bits, to code / 1023.
            float scale = 65535.0 / (64.0 * 1023.0);
            float y = sample_bilinear(plane0, sample_pos, src_size).x;
            float2 uv = sample_bilinear(plane1, chroma_pos(sample_pos, siting),
                                        half_size).xy;
            yuv = float3(y, uv.x, uv.y) * scale;
        } else {
            bits = 10u;
            float4 y_texel = sample_bilinear(plane0, sample_pos, src_size);
            float y = ngpu_p010_decode(y_texel.xy);
            // Packed 10-bit codes cannot be bilinear-mixed; take
            // the chroma texel whose sited center is nearest.
            int2 ctexel = int2(floor(chroma_pos(sample_pos, siting)));
            float4 uv_texel = load_clamped(plane1, ctexel, half_size);
            float u = ngpu_p010_decode(uv_texel.xy);
            float v = ngpu_p010_decode(uv_texel.zw);
            yuv = float3(y, u, v);
        }
        src = float4(yuv_to_working(yuv, matrix, range, transfer, primaries, working, bits), 1.0);
    }

    float4 d = dst[pix];
    float a = clamp(src.a * opacity, 0.0, 1.0);
    if (blend == 7u) {
        dst[pix] = float4(d.rgb, d.a * a);
        return;
    }
    if (blend == 8u) {
        float luma = dot(src.rgb, float3(0.2126, 0.7152, 0.0722));
        dst[pix] = float4(d.rgb, d.a * clamp(luma * opacity, 0.0, 1.0));
        return;
    }
    float3 blended = float3(
        blend_channel(d.r, src.r, blend),
        blend_channel(d.g, src.g, blend),
        blend_channel(d.b, src.b, blend));
    float3 rgb = blended * a + d.rgb * (1.0 - a);
    float alpha = a + d.a * (1.0 - a);
    dst[pix] = float4(rgb, alpha);
}
