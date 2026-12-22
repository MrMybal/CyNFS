// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// MacCormack / semi-Lagrangian advection of the quantities of one grid (mirrors advectFields): one
// velocity component, or density (A) and temperature (B), which share the backtraces.
//   pass 0: hat = src(backtrace(x, +dt)), and the min / max of the 8 samples read in tilde / dst
//           (semi-Lagrangian: dst = hat * decay, no other pass)
//   pass 1: dst = clamp(hat + 0.5 (src - hat(backtrace(x, -dt))), min, max) * decay
// The velocity (U, V, W) is always the velocity at the beginning of the step.

import cynnl;
import cynfs;

[[vk::binding(0, 0)]] StructuredBuffer<CynfsGrid> gGrid;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> gU;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gV;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gW;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gSrcA;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> gHatA;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> gTildeA;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> gDstA;
[[vk::binding(8, 0)]] RWStructuredBuffer<float> gSrcB; // read and written only when which = 3
[[vk::binding(9, 0)]] RWStructuredBuffer<float> gHatB;
[[vk::binding(10, 0)]] RWStructuredBuffer<float> gTildeB;
[[vk::binding(11, 0)]] RWStructuredBuffer<float> gDstB;

struct PushConstants {
    uint which;          // 0 U, 1 V, 2 W, 3 density (A) and temperature (B)
    uint pass;           // 0, 1 (see above)
    uint semiLagrangian; // 1: pass 0 writes dst directly
    float decayA;
    float decayB;
};
[[vk::push_constant]] PushConstants pc;

void forward(RWStructuredBuffer<float> src, RWStructuredBuffer<float> hat, RWStructuredBuffer<float> tilde,
             RWStructuredBuffer<float> dst, uint i, uint3 size, float3 g, float decay) {
    if (pc.semiLagrangian != 0u) {
        dst[i] = cynfsTrilinear(src, 0u, size, g) * decay;
        return;
    }
    float3 r = cynfsTrilinearRange(src, size, g);
    hat[i] = r.x;
    tilde[i] = r.y;
    dst[i] = r.z;
}

void correct(RWStructuredBuffer<float> src, RWStructuredBuffer<float> hat, RWStructuredBuffer<float> tilde,
             RWStructuredBuffer<float> dst, uint i, uint3 size, float3 g, float decay) {
    float back = cynfsTrilinear(hat, 0u, size, g);
    float corrected = hat[i] + 0.5 * (src[i] - back);
    dst[i] = clamp(corrected, tilde[i], dst[i]) * decay;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    CynfsGrid g = gGrid[0];
    uint3 size = cynfsFieldSize(g, pc.which);
    uint i = cynnlLinearThreadIndex(gid, gtid, 64u);
    if (i >= size.x * size.y * size.z) return;
    float3 origin = cynfsFieldOrigin(pc.which);
    float3 p = float3(cynfsUnflatten(i, size)) + origin;
    float3 b = cynfsBacktrace(g, gU, gV, gW, p, pc.pass == 0u ? g.dt : -g.dt) - origin;
    if (pc.pass == 0u) {
        forward(gSrcA, gHatA, gTildeA, gDstA, i, size, b, pc.decayA);
        if (pc.which == 3u) forward(gSrcB, gHatB, gTildeB, gDstB, i, size, b, pc.decayB);
    } else {
        correct(gSrcA, gHatA, gTildeA, gDstA, i, size, b, pc.decayA);
        if (pc.which == 3u) correct(gSrcB, gHatB, gTildeB, gDstB, i, size, b, pc.decayB);
    }
}
