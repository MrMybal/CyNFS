// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Divergence of the face velocities (0 in solids) and max |div| over the fluid cells
// (atomicMax on the float bits, valid for non-negative floats) into gStats[slot].

import cynnl;
import cynfs;

[[vk::binding(0, 0)]] StructuredBuffer<CynfsGrid> gGrid;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gSolid;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gU;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gV;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gW;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> gDiv;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> gStats;

struct PushConstants {
    uint statSlot;
    uint pad0, pad1, pad2;
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    CynfsGrid g = gGrid[0];
    uint c = cynnlLinearThreadIndex(gid, gtid, 64u);
    if (c >= g.cellCount) return;
    if (gSolid[c] != 0u) {
        gDiv[c] = 0.0;
        return;
    }
    uint3 q = cynfsUnflatten(c, uint3(g.nx, g.ny, g.nz));
    float d = (gU[cynfsUIndex(g, q.x + 1u, q.y, q.z)] - gU[cynfsUIndex(g, q.x, q.y, q.z)]) +
              (gV[cynfsVIndex(g, q.x, q.y + 1u, q.z)] - gV[cynfsVIndex(g, q.x, q.y, q.z)]) +
              (gW[cynfsWIndex(g, q.x, q.y, q.z + 1u)] - gW[cynfsWIndex(g, q.x, q.y, q.z)]);
    gDiv[c] = d;
    uint bits = asuint(abs(d));
    InterlockedMax(gStats[pc.statSlot], bits);
}
