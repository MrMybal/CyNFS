// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// One colour of a Red-Black Gauss-Seidel sweep (in place), colour = (x + y + z) & 1.

import cynnl;
import cynfs;

[[vk::binding(0, 0)]] StructuredBuffer<CynfsGrid> gGrid;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gStencil;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gDiv;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gP;

struct PushConstants {
    uint color;
    float omega;
    uint pad0, pad1;
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    CynfsGrid g = gGrid[0];
    uint c = cynnlLinearThreadIndex(gid, gtid, 64u);
    if (c >= g.cellCount) return;
    uint3 q = cynfsUnflatten(c, uint3(g.nx, g.ny, g.nz));
    if (((q.x + q.y + q.z) & 1u) != pc.color) return;
    uint s = gStencil[c];
    uint dg = cynfsStencilDiag(s);
    if (dg == 0u) {
        gP[c] = 0.0;
        return;
    }
    float gs = (cynfsNeighborSum(g, gP, c, s) - gDiv[c]) / float(dg);
    gP[c] = (1.0 - pc.omega) * gP[c] + pc.omega * gs;
}
