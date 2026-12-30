import ngpu_std;

// Post effects, linear working space. Modes:
// 0 blur H, 1 blur V, 2 radial, 3 directional, 4 chromatic,
// 5 displacement, 6 grade, 7 curves, 8 hsl, 9 lut3d,
// 10 bloom extract, 11 tent downsample, 12 add upsampled aux * scale,
// 13 depth of field (aux = depth, R), 14 motion blur (aux = velocity, RG).
// params: float4 array, layout per mode (see lib.rs encode_post).

float4 load_clamp(Interpolated<float4> tex, int2 p, uint2 size) {
    int2 c = clamp(p, int2(0, 0), int2(size) - 1);
    return tex.Load(int3(c, 0));
}

float4 sample_bilinear(Interpolated<float4> tex, float2 uv, uint2 size) {
    float2 p = uv * float2(size) - 0.5;
    int2 base = int2(floor(p));
    float2 f = p - float2(base);
    float4 a = load_clamp(tex, base, size);
    float4 b = load_clamp(tex, base + int2(1, 0), size);
    float4 c = load_clamp(tex, base + int2(0, 1), size);
    float4 d = load_clamp(tex, base + int2(1, 1), size);
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

float3 rgb_to_hsl(float3 rgb) {
    float mx = max(rgb.r, max(rgb.g, rgb.b));
    float mn = min(rgb.r, min(rgb.g, rgb.b));
    float l = (mx + mn) * 0.5;
    float d = mx - mn;
    if (d < 1e-6) { return float3(0.0, 0.0, l); }
    float s = d / (1.0 - abs(2.0 * l - 1.0) + 1e-6);
    float h;
    if (mx == rgb.r) { h = 60.0 * fmod((rgb.g - rgb.b) / d, 6.0); }
    else if (mx == rgb.g) { h = 60.0 * ((rgb.b - rgb.r) / d + 2.0); }
    else { h = 60.0 * ((rgb.r - rgb.g) / d + 4.0); }
    if (h < 0.0) { h += 360.0; }
    return float3(h, s, l);
}

float3 straight(float4 color) {
    return color.a > 0.0 ? color.rgb / color.a : color.rgb;
}

// Color operations work on straight color and leave clear pixels clear.
float4 premultiply(float3 rgb, float4 source) {
    return source.a > 0.0 ? float4(rgb * source.a, source.a) : source;
}

float hue_channel(float p, float q, float t) {
    if (t < 0.0) { t += 1.0; }
    if (t > 1.0) { t -= 1.0; }
    if (t < 1.0 / 6.0) { return p + (q - p) * 6.0 * t; }
    if (t < 0.5) { return q; }
    if (t < 2.0 / 3.0) { return p + (q - p) * (2.0 / 3.0 - t) * 6.0; }
    return p;
}

float3 hsl_to_rgb(float3 hsl) {
    float h = fmod(hsl.x, 360.0);
    if (h < 0.0) { h += 360.0; }
    h /= 360.0;
    float s = clamp(hsl.y, 0.0, 1.0);
    float l = clamp(hsl.z, 0.0, 1.0);
    if (s < 1e-6) { return float3(l, l, l); }
    float q = select(l < 0.5, l * (1.0 + s), l + s - l * s);
    float p = 2.0 * l - q;
    return float3(hue_channel(p, q, h + 1.0 / 3.0),
                  hue_channel(p, q, h),
                  hue_channel(p, q, h - 1.0 / 3.0));
}

[ngpu_compute]
[numthreads(16, 16, 1)]
void cs_main(DirectSpatial<float4> dst, Interpolated<float4> src,
             Interpolated<float4> aux, BufRO<float4> params,
             BufRO<float4> lut,
             uint width, uint height, uint src_width, uint src_height,
             uint aux_width, uint aux_height, uint mode, ThreadId id) {
    if (id.x >= width || id.y >= height) { return; }
    int2 p = int2(id.xy);
    uint2 size = uint2(width, height);
    uint2 src_size = uint2(src_width, src_height);
    uint2 aux_size = uint2(aux_width, aux_height);
    float2 uv = (float2(id.xy) + 0.5) / float2(size);
    float4 center = load_clamp(src, p, src_size);
    float4 result = center;

    if (mode == 0u || mode == 1u) {
        float sigma = params[0].x;
        int radius = int(min(ceil(sigma * 3.0), 64.0));
        int2 dir = select(mode == 0u, int2(1, 0), int2(0, 1));
        float4 sum = float4(0.0);
        float weight_sum = 0.0;
        for (int i = -64; i <= 64; i++) {
            if (abs(i) > radius) { continue; }
            float w = exp(-float(i * i) / (2.0 * sigma * sigma));
            sum += load_clamp(src, p + dir * i, src_size) * w;
            weight_sum += w;
        }
        result = sum / weight_sum;
    } else if (mode == 2u) {
        float2 c = params[0].xy;
        float strength = params[0].z;
        int samples = int(params[0].w);
        float4 sum = float4(0.0);
        for (int i = 0; i < 64; i++) {
            if (i >= samples) { continue; }
            float t = samples <= 1 ? 0.0 : float(i) / float(samples - 1);
            float2 sample_uv = lerp(uv, c, strength * t);
            sum += sample_bilinear(src, sample_uv, src_size);
        }
        result = sum / float(samples);
    } else if (mode == 3u) {
        float2 dir = params[0].xy;
        float length = params[0].z;
        int samples = int(params[0].w);
        float4 sum = float4(0.0);
        for (int i = 0; i < 64; i++) {
            if (i >= samples) { continue; }
            float t = samples <= 1 ? 0.0 : float(i) / float(samples - 1) - 0.5;
            int2 offset = int2(round(dir * length * t));
            sum += load_clamp(src, p + offset, src_size);
        }
        result = sum / float(samples);
    } else if (mode == 4u) {
        float amount = params[0].x;
        float2 delta = (uv - 0.5) * 2.0;
        float2 offset = delta * amount / float2(size);
        result = float4(
            sample_bilinear(src, uv + offset, src_size).r,
            center.g,
            sample_bilinear(src, uv - offset, src_size).b,
            max(center.a, max(sample_bilinear(src, uv + offset, src_size).a,
                              sample_bilinear(src, uv - offset, src_size).a)));
    } else if (mode == 5u) {
        float scale = params[0].x;
        float4 map = sample_bilinear(aux, uv, aux_size);
        float2 offset = (map.rg - 0.5) * 2.0 * scale / float2(size);
        result = sample_bilinear(src, uv + offset, src_size);
    } else if (mode == 6u) {
        float3 lift = params[0].rgb;
        float3 gamma = params[1].rgb;
        float3 gain = params[2].rgb;
        float saturation = params[3].x;
        float3 color = straight(center);
        float3 v = color * gain + lift * (1.0 - clamp(color, 0.0, 1.0));
        v = pow(max(v, 0.0), 1.0 / gamma);
        float luma = dot(v, float3(0.2126, 0.7152, 0.0722));
        result = premultiply(luma + (v - luma) * saturation, center);
    } else if (mode == 7u) {
        float3 x = straight(center);
        float3 rgb = float3(
            ((params[0].x * x.r + params[0].y) * x.r + params[0].z) * x.r + params[0].w,
            ((params[1].x * x.g + params[1].y) * x.g + params[1].z) * x.g + params[1].w,
            ((params[2].x * x.b + params[2].y) * x.b + params[2].z) * x.b + params[2].w);
        result = premultiply(rgb, center);
    } else if (mode == 8u) {
        float3 hsl = rgb_to_hsl(clamp(straight(center), 0.0, 1.0));
        float width_deg = params[1].y;
        float weight = 1.0;
        if (width_deg < 360.0) {
            float d = abs(fmod(hsl.x - params[1].x + 540.0, 360.0) - 180.0);
            weight = clamp(1.0 - d / (width_deg * 0.5), 0.0, 1.0);
        }
        hsl.x += params[0].x * weight;
        hsl.y *= lerp(1.0, params[0].y, weight);
        hsl.z += params[0].z * weight;
        result = premultiply(hsl_to_rgb(hsl), center);
    } else if (mode == 9u) {
        int n = int(params[0].x);
        float3 coord = clamp(straight(center), 0.0, 1.0) * float(n - 1);
        int3 base = int3(floor(coord));
        float3 f = coord - float3(base);
        int3 hi = min(base + 1, n - 1);
        float3 c00 = lerp(lut[(base.z * n + base.y) * n + base.x].rgb,
                          lut[(base.z * n + base.y) * n + hi.x].rgb, f.x);
        float3 c10 = lerp(lut[(base.z * n + hi.y) * n + base.x].rgb,
                          lut[(base.z * n + hi.y) * n + hi.x].rgb, f.x);
        float3 c01 = lerp(lut[(hi.z * n + base.y) * n + base.x].rgb,
                          lut[(hi.z * n + base.y) * n + hi.x].rgb, f.x);
        float3 c11 = lerp(lut[(hi.z * n + hi.y) * n + base.x].rgb,
                          lut[(hi.z * n + hi.y) * n + hi.x].rgb, f.x);
        result = premultiply(lerp(lerp(c00, c10, f.y), lerp(c01, c11, f.y), f.z), center);
    } else if (mode == 10u) {
        float threshold = params[0].x;
        float knee = max(params[0].y, 1e-6);
        float luma = dot(center.rgb, float3(0.2126, 0.7152, 0.0722));
        float soft = clamp(luma - threshold + knee, 0.0, 2.0 * knee);
        soft = soft * soft / (4.0 * knee + 1e-6);
        float contribution = max(soft, luma - threshold) / max(luma, 1e-6);
        result = float4(center.rgb * contribution, center.a);
    } else if (mode == 11u) {
        // Tent downsample: dst texel covers 2x2 src texels.
        float2 base_uv = uv;
        float2 texel = 1.0 / float2(src_size);
        float4 sum = sample_bilinear(src, base_uv, src_size) * 4.0;
        sum += sample_bilinear(src, base_uv + float2(texel.x, 0.0), src_size) * 2.0;
        sum += sample_bilinear(src, base_uv - float2(texel.x, 0.0), src_size) * 2.0;
        sum += sample_bilinear(src, base_uv + float2(0.0, texel.y), src_size) * 2.0;
        sum += sample_bilinear(src, base_uv - float2(0.0, texel.y), src_size) * 2.0;
        sum += sample_bilinear(src, base_uv + texel, src_size);
        sum += sample_bilinear(src, base_uv - texel, src_size);
        sum += sample_bilinear(src, base_uv + float2(texel.x, -texel.y), src_size);
        sum += sample_bilinear(src, base_uv + float2(-texel.x, texel.y), src_size);
        result = sum / 16.0;
    } else if (mode == 12u) {
        float scale = params[0].x;
        float4 up = sample_bilinear(aux, uv, aux_size);
        // Glow outside the shape needs coverage to survive compositing.
        float3 glow = up.rgb * scale;
        float cover = clamp(max(glow.r, max(glow.g, glow.b)), 0.0, 1.0);
        result = float4(center.rgb + glow, center.a + cover * (1.0 - center.a));
    } else if (mode == 13u) {
        // params[0] = focus_depth, aperture, max_radius, blades.
        float focus = params[0].x;
        float aperture = params[0].y;
        float max_radius = params[0].z;
        int blades = int(params[0].w);
        float depth = load_clamp(aux, p, aux_size).r;
        float radius = min(aperture * abs(depth - focus) / max(depth, 1e-6),
                           max_radius);
        if (radius < 0.5) {
            result = center;
        } else {
            float4 sum = float4(0.0);
            float weight_sum = 0.0;
            for (int i = 0; i < 32; i++) {
                float frac = (float(i) + 0.5) / 32.0;
                float r = radius * sqrt(frac);
                float theta = float(i) * 2.399963;
                if (blades >= 3) {
                    // Polygon bokeh: pull the disc boundary in between
                    // blade vertices.
                    float sector = 6.2831853 / float(blades);
                    float a = fmod(theta, sector) - sector * 0.5;
                    r *= cos(sector * 0.5) / max(cos(a), 1e-6);
                }
                int2 offset = int2(round(float2(cos(theta), sin(theta)) * r));
                float4 sample = load_clamp(src, p + offset, src_size);
                float sample_depth = load_clamp(aux, p + offset, aux_size).r;
                float sample_radius = min(
                    aperture * abs(sample_depth - focus) / max(sample_depth, 1e-6),
                    max_radius);
                // Gather weight: a sample contributes where its own
                // CoC reaches this pixel; in-focus foreground does
                // not bleed over blurred background.
                float w = clamp(sample_radius - length(float2(offset)) + 1.0,
                                0.0, 1.0);
                sum += sample * w;
                weight_sum += w;
            }
            result = weight_sum > 1e-6 ? sum / weight_sum : center;
        }
    } else if (mode == 14u) {
        // params[0] = shutter, samples. aux RG = velocity, px/frame.
        float shutter = params[0].x;
        int samples = int(params[0].y);
        float2 velocity = load_clamp(aux, p, aux_size).rg * shutter;
        float4 sum = float4(0.0);
        for (int i = 0; i < 64; i++) {
            if (i >= samples) { continue; }
            float t = samples <= 1 ? 0.0 : float(i) / float(samples - 1) - 0.5;
            float2 sample_uv = uv + velocity * t / float2(size);
            sum += sample_bilinear(src, sample_uv, src_size);
        }
        result = sum / float(samples);
    }
    dst[id.xy] = result;
}
