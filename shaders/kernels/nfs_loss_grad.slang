// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Physics-informed loss of the pressure predictor (mirrors physicsLoss in physics_loss.cpp),
// q = network output, qGT = p_GT / (s K), dn = d / s, over the active cells (diag > 0):
//   pass 0: r = dn + K A q;  per-workgroup partial sums of (q - qGT)^2 and r^2 -> gPartials
//   pass 1: dL/dq = cL2 (q - qGT) + cDiv (A r)   with cL2 = 2 wL2 / N, cDiv = 2 lambda K / N

import cynnl;
import cynfs;

[[vk::binding(0, 0)]] StructuredBuffer<CynfsGrid> gGrid;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gStencil;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gQ;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gQGT;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gDn;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> gR;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> gGrad;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> gPartials;

struct PushConstants {
    uint pass;
    float outputScale;
    float cL2;
    float cDiv;
    uint partialBase;
    uint pad0, pad1, pad2;
};
[[vk::push_constant]] PushConstants pc;

groupshared float sL2[64];
groupshared float sDiv[64];

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    CynfsGrid g = gGrid[0];
    uint c = cynnlLinearThreadIndex(gid, gtid, 64u);
    bool valid = c < g.cellCount;
    uint s = valid ? gStencil[c] : 0u;
    bool active = valid && cynfsStencilDiag(s) != 0u;
    if (pc.pass == 0u) {
        float e = 0.0, r = 0.0;
        if (active) {
            e = gQ[c] - gQGT[c];
            r = gDn[c] + pc.outputScale * cynfsApplyPoisson(g, gQ, c, s);
        }
        if (valid) gR[c] = r;
        sL2[gtid.x] = e * e;
        sDiv[gtid.x] = r * r;
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = 32u; stride > 0u; stride >>= 1u) {
            if (gtid.x < stride) {
                sL2[gtid.x] += sL2[gtid.x + stride];
                sDiv[gtid.x] += sDiv[gtid.x + stride];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (gtid.x == 0u) {
            uint grp = cynnlLinearGroupIndex(gid);
            gPartials[pc.partialBase + 2u * grp + 0u] = sL2[0];
            gPartials[pc.partialBase + 2u * grp + 1u] = sDiv[0];
        }
    } else {
        if (!valid) return;
        gGrad[c] = active ? pc.cL2 * (gQ[c] - gQGT[c]) + pc.cDiv * cynfsApplyPoisson(g, gR, c, s) : 0.0;
    }
}
