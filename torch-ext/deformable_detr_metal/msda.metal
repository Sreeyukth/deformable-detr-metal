#include <metal_stdlib>
using namespace metal;

// HEAD_DIM4 (head_dim / 4) is prepended by op.py so the channel loops unroll.

// value:   [batch, tokens, heads, head_dim]
// loc:     [batch, queries, heads, levels, points, 2]  (x, y), normalised to 0..1
// weight:  [batch, queries, heads, levels, points]
// out:     [batch, queries, heads * head_dim]
// levels_: per level (height, width, first token)
// dims:    tokens, queries, heads, levels, points
kernel void msda_forward(
    device packed_float4*        out     [[buffer(0)]],
    device const packed_float4*  value   [[buffer(1)]],
    device const packed_float2*  loc     [[buffer(2)]],
    device const float*          weight  [[buffer(3)]],
    constant long*               levels_ [[buffer(4)]],
    constant long*               dims    [[buffer(5)]],
    uint3 tid [[thread_position_in_grid]])   // (head, query, batch)
{
    const uint tokens = uint(dims[0]), queries = uint(dims[1]), heads = uint(dims[2]);
    const uint n_levels = uint(dims[3]), n_points = uint(dims[4]);

    const uint slot = (tid.z * queries + tid.y) * heads + tid.x;
    device const packed_float2* q_loc = loc + slot * n_levels * n_points;
    device const float* q_weight = weight + slot * n_levels * n_points;
    device const packed_float4* head_value = value + (tid.z * tokens * heads + tid.x) * HEAD_DIM4;
    const uint token_stride = heads * HEAD_DIM4;

    float4 acc[HEAD_DIM4];
    for (uint c = 0; c < HEAD_DIM4; ++c) acc[c] = 0.0f;

    for (uint l = 0; l < n_levels; ++l) {
        const int h = int(levels_[3 * l]), w = int(levels_[3 * l + 1]);
        const float2 size = float2(w, h);
        device const packed_float4* level_value = head_value + uint(levels_[3 * l + 2]) * token_stride;

        for (uint p = 0; p < n_points; ++p) {
            const uint s = l * n_points + p;
            // Far-away points are clamped to just outside the map, where every corner is skipped.
            const float2 pos = clamp(float2(q_loc[s]) * size - 0.5f, float2(-2.0f), size + 1.0f);
            const float2 base = floor(pos);
            const float2 f = pos - base;
            const int2 p0 = int2(base);
            const float a = q_weight[s];

            for (int dy = 0; dy < 2; ++dy) {
                const int y = p0.y + dy;
                if (y < 0 || y >= h) continue;
                const float wy = a * (dy ? f.y : 1.0f - f.y);
                for (int dx = 0; dx < 2; ++dx) {
                    const int x = p0.x + dx;
                    if (x < 0 || x >= w) continue;
                    const float wxy = wy * (dx ? f.x : 1.0f - f.x);
                    device const packed_float4* v = level_value + uint(y * w + x) * token_stride;
                    for (uint c = 0; c < HEAD_DIM4; ++c) acc[c] += wxy * float4(v[c]);
                }
            }
        }
    }

    device packed_float4* o = out + slot * HEAD_DIM4;
    for (uint c = 0; c < HEAD_DIM4; ++c) o[c] = packed_float4(acc[c]);
}
