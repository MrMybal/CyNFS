// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// MacCormack / semi-Lagrangian advection of one field (mirrors advectField):
//   pass 0: hat   = src(backtrace(x, +dt))            (semi-Lagrangian: dst = hat * decay)
//   pass 1: tilde = hat(backtrace(x, -dt))
//   pass 2: dst   = clamp(hat + 0.5 (src - tilde), min/max of the forward stencil) * decay
// The velocity (U, V, W) is always the velocity at the beginning of the step.

import cynnl;
import cynfs;

[[vk::binding(0, 0)]] StructuredBuffer<CynfsGrid> gGrid;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> gU;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gV;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gW;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gSrc;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> gHat;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> gTilde;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> gDst;

struct PushConstants {
    uint which;          // 0 U, 1 V, 2 W, 3 cell scalar
    uint pass;           // 0, 1, 2 (see above)
    uint semiLagrangian; // 1: pass 0 writes dst directly
    float decay;
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    CynfsGrid g = gGrid[0];
    uint3 size = cynfsFieldSize(g, pc.which);
    uint i = cynnlLinearThreadIndex(gid, gtid, 64u);
    if (i >= size.x * size.y * size.z) return;
    float3 origin = cynfsFieldOrigin(pc.which);
    float3 p = float3(cynfsUnflatten(i, size)) + origin;
    if (pc.pass == 0u) {
        float3 b = cynfsBacktrace(g, gU, gV, gW, p, g.dt);
        float h = cynfsTrilinear(gSrc, 0u, size, b - origin);
        if (pc.semiLagrangian != 0u) {
            gDst[i] = h * pc.decay;
        } else {
            gHat[i] = h;
        }
    } else if (pc.pass == 1u) {
        float3 b = cynfsBacktrace(g, gU, gV, gW, p, -g.dt);
        gTilde[i] = cynfsTrilinear(gHat, 0u, size, b - origin);
    } else {
        float3 b = cynfsBacktrace(g, gU, gV, gW, p, g.dt);
        float2 mm = cynfsCornerMinMax(gSrc, size, b - origin);
        float corrected = gHat[i] + 0.5 * (gSrc[i] - gTilde[i]);
        gDst[i] = clamp(corrected, mm.x, mm.y) * pc.decay;
    }
}
