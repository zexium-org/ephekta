import ngpu_std;

// Extrudes the opaque outline of an image into side-wall triangles
// with marching squares, and bounds them with an implicit binary BVH.
// A histogram pyramid over Morton-ordered cells compacts the output,
// so neighbouring triangle slots are neighbouring in space and the
// hierarchy needs no sort.
//
// heap: node n has children 2n and 2n + 1; leaves start at side * side.
// vertices: 2 float4 per vertex,
//   (screen x * w, screen y * w, depth w, side shade; negative on the caps),
//   homogeneous so that a rasterizer clips what passes behind the eye,
//   (image pixel.xy, opacity, 0).
//   Slots [0, SEGMENTS * 6) are walls, the last 12 the two caps.
// nodes: (min, max) per node, node 1 is the root, leaf j = SEGMENTS + j
//   bounds wall segment j.
// params: mvp columns[4], rows[3], [width, height, half_depth, threshold],
//         [cell, columns, rows, side], [shade, opacity, 0, 0]

static const uint SEGMENTS = 131072u;
static const float EMPTY = 1e30;

static const float2 CORNER[4] = { float2(0, 0), float2(1, 0), float2(1, 1), float2(0, 1) };
// Outline segments per corner mask as (from edge, to edge);
// edges are 0 top, 1 right, 2 bottom, 3 left.
static const int2 SEGMENT[32] = {
    int2(-1), int2(-1), int2(3, 0), int2(-1), int2(0, 1), int2(-1), int2(3, 1), int2(-1),
    int2(1, 2), int2(-1), int2(3, 0), int2(1, 2), int2(0, 2), int2(-1), int2(3, 2), int2(-1),
    int2(2, 3), int2(-1), int2(2, 0), int2(-1), int2(0, 1), int2(2, 3), int2(2, 1), int2(-1),
    int2(1, 3), int2(-1), int2(1, 0), int2(-1), int2(0, 3), int2(-1), int2(-1), int2(-1)
};

uint even_bits(uint v) {
    v &= 0x55555555u;
    v = (v | (v >> 1u)) & 0x33333333u;
    v = (v | (v >> 2u)) & 0x0f0f0f0fu;
    v = (v | (v >> 4u)) & 0x00ff00ffu;
    return (v | (v >> 8u)) & 0x0000ffffu;
}

float alpha_at(Interpolated<float4> image, float2 pixel, float2 size) {
    if (any(pixel < 0.0) || any(pixel >= size)) { return 0.0; }
    return image.Load(int3(int2(pixel), 0)).a;
}

// Corner alphas of a cell. The grid starts one cell outside the image,
// which closes outlines that touch its border.
uint corner_bits(Interpolated<float4> image, BufRO<float4> params, uint2 cell,
                 out float alpha[4]) {
    float2 size = params[7].xy;
    uint bits = 0u;
    for (uint i = 0u; i < 4u; i++) {
        float2 pixel = (float2(cell) - 1.0 + CORNER[i]) * params[8].x + 0.5;
        alpha[i] = alpha_at(image, pixel, size);
        if (alpha[i] >= params[7].w) { bits |= 1u << i; }
    }
    return bits;
}

// (screen x * w, screen y * w, w) of an image pixel at local depth z.
float4 project(BufRO<float4> params, float2 pixel, float z) {
    float2 size = params[7].xy;
    float3 ndc = float3(pixel.x / size.x * 2.0 - 1.0, 1.0 - pixel.y / size.y * 2.0, 1.0);
    float3 at = float3(dot(params[4].xyz, ndc), dot(params[5].xyz, ndc), dot(params[6].xyz, ndc));
    float2 local = at.xy / at.z;
    float4 clip = params[0] * local.x + params[1] * local.y + params[2] * z + params[3];
    float2 screen = float2(clip.x + clip.w, clip.w - clip.y) * 0.5 * size;
    return float4(screen, clip.w, 0.0);
}

void store(Scattered<float4> vertices, uint index, float4 position, float shade,
           float2 pixel, float opacity) {
    vertices[index * 2u] = float4(position.xyz, shade);
    vertices[index * 2u + 1u] = float4(pixel, opacity, 0.0);
}

void emit_caps(BufRO<float4> params, Scattered<float4> vertices) {
    static const float2 QUAD[6] = {
        float2(0, 0), float2(1, 0), float2(1, 1), float2(0, 0), float2(1, 1), float2(0, 1)
    };
    for (uint v = 0u; v < 12u; v++) {
        float2 pixel = QUAD[v % 6u] * params[7].xy;
        float z = v < 6u ? params[7].z : -params[7].z;
        store(vertices, SEGMENTS * 6u + v, project(params, pixel, z), -1.0, pixel, params[9].y);
    }
}

// Writes wall segment `slot` of `cell` and returns its bounds.
void emit_wall(Interpolated<float4> image, BufRO<float4> params, Scattered<float4> vertices,
               uint slot, uint2 cell, uint which, out float3 low, out float3 high) {
    float alpha[4];
    uint bits = corner_bits(image, params, cell, alpha);
    int2 edges = SEGMENT[bits * 2u + which];
    float threshold = params[7].w;
    float2 ends[2];
    float2 inner[2];
    for (uint e = 0u; e < 2u; e++) {
        uint from = uint(edges[e]);
        uint to = (from + 1u) % 4u;
        float t = saturate((threshold - alpha[from]) / (alpha[to] - alpha[from]));
        float2 base = float2(cell) - 1.0;
        ends[e] = (base + lerp(CORNER[from], CORNER[to], t)) * params[8].x + 0.5;
        // Colors come from the opaque corner beside the outline.
        inner[e] = (base + CORNER[alpha[from] >= threshold ? from : to]) * params[8].x + 0.5;
    }
    float2 along = normalize(ends[1] - ends[0] + 1e-6);
    float2 normal = float2(along.y, -along.x);
    float shade = params[9].x * (0.7 + 0.3 * abs(dot(normal, float2(0.6, 0.8))));
    static const uint PICK[6] = { 0u, 1u, 1u, 0u, 1u, 0u };
    static const float SIDE[6] = { -1.0, -1.0, 1.0, -1.0, 1.0, 1.0 };
    low = float3(EMPTY);
    high = float3(-EMPTY);
    // Rays skip a wall that reaches behind the eye.
    bool bounded = true;
    for (uint v = 0u; v < 6u; v++) {
        float4 position = project(params, ends[PICK[v]], SIDE[v] * params[7].z);
        store(vertices, slot * 6u + v, position, shade, inner[PICK[v]], params[9].y);
        bounded = bounded && position.z > 1.0;
        if (bounded) {
            float3 point = float3(position.xy / position.z, position.z);
            low = min(low, point);
            high = max(high, point);
        }
    }
    if (!bounded) {
        low = float3(EMPTY);
        high = float3(-EMPTY);
    }
}

// mode 0: segments per cell, 1: sum one heap level, 2: emit triangles,
// 3: bound one BVH level. `first` is the first node of the level.
[ngpu_compute]
[numthreads(64, 1, 1)]
void cs_main(Interpolated<float4> image, BufRO<float4> params, Scattered<uint> heap,
             Scattered<float4> vertices, Scattered<float4> nodes,
             uint mode, uint first, ThreadId id) {
    uint side = uint(params[8].w);
    uint leaves = side * side;
    uint i = id.x;
    if (mode == 0u) {
        if (i >= leaves) { return; }
        uint2 cell = uint2(even_bits(i), even_bits(i >> 1u));
        uint count = 0u;
        if (cell.x < uint(params[8].y) && cell.y < uint(params[8].z)) {
            float alpha[4];
            uint bits = corner_bits(image, params, cell, alpha);
            for (uint s = 0u; s < 2u; s++) {
                if (SEGMENT[bits * 2u + s].x >= 0) { count++; }
            }
        }
        heap[leaves + i] = count;
    } else if (mode == 1u) {
        if (i >= first) { return; }
        uint node = first + i;
        heap[node] = heap[node * 2u] + heap[node * 2u + 1u];
    } else if (mode == 2u) {
        if (i >= SEGMENTS) { return; }
        if (i == 0u) { emit_caps(params, vertices); }
        float3 low = float3(EMPTY);
        float3 high = float3(-EMPTY);
        if (i < heap[1]) {
            uint rank = i;
            uint node = 1u;
            while (node < leaves) {
                node *= 2u;
                uint left = heap[node];
                if (rank >= left) {
                    rank -= left;
                    node++;
                }
            }
            uint leaf = node - leaves;
            uint2 cell = uint2(even_bits(leaf), even_bits(leaf >> 1u));
            emit_wall(image, params, vertices, i, cell, rank, low, high);
        } else {
            for (uint v = 0u; v < 6u; v++) {
                store(vertices, i * 6u + v, float4(0.0), 0.0, float2(0.0), 0.0);
            }
        }
        nodes[(SEGMENTS + i) * 2u] = float4(low, 0.0);
        nodes[(SEGMENTS + i) * 2u + 1u] = float4(high, 0.0);
    } else {
        if (i >= first) { return; }
        uint node = first + i;
        nodes[node * 2u] = min(nodes[node * 4u], nodes[node * 4u + 2u]);
        nodes[node * 2u + 1u] = max(nodes[node * 4u + 1u], nodes[node * 4u + 3u]);
    }
}
