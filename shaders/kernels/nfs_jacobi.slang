// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// One damped Jacobi sweep of A p = -d (mirrors jacobiSweep): p' = (1 - w) p + w (sum - d) / diag.

import cynnl;
import cynfs;

[[vk::binding(0, 0)]] StructuredBuffer<CynfsGrid> gGrid;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gStencil;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gDiv;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gPIn;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gPOut;

struct PushConstants {
    float omega;
    uint pad0, pad1, pad2;
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    CynfsGrid g = gGrid[0];
    uint c = cynnlLinearThreadIndex(gid, gtid, 64u);
    if (c >= g.cellCount) return;
    uint s = gStencil[c];
    uint dg = cynfsStencilDiag(s);
    if (dg == 0u) {
        gPOut[c] = 0.0;
        return;
    }
    float jac = (cynfsNeighborSum(g, gPIn, c, s) - gDiv[c]) / float(dg);
    gPOut[c] = (1.0 - pc.omega) * gPIn[c] + pc.omega * jac;
}
