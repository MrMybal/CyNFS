// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Feature rows [cellCount][F] of the neural pressure predictor (batch inference / GPU training).

import cynnl;
import cynfs;

[[vk::binding(0, 0)]] StructuredBuffer<CynfsGrid> gGrid;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> gPyrDiv;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gPyrSolid;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gFeatures;

struct PushConstants {
    uint featureCount;
    uint pad0, pad1, pad2;
};
[[vk::push_constant]] PushConstants pc;

// 64 cells per group: feature k is computed for 64 adjacent cells at a time (coalesced pyramid
// reads), staged in groupshared memory, then the 64 x F tile is written contiguously.
static const uint kMaxF = 8u * CYNFS_MAX_LEVELS + 4u;
groupshared float gsTile[64u * kMaxF];

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    CynfsGrid g = gGrid[0];
    uint F = min(pc.featureCount, kMaxF);
    uint c = cynnlLinearThreadIndex(gid, gtid, 64u);
    uint t = gtid.x;
    uint base = c - t;
    if (c < g.cellCount) {
        uint3 q = cynfsUnflatten(c, uint3(g.nx, g.ny, g.nz));
        for (uint k = 0u; k < F; ++k) gsTile[t * F + k] = cynfsCellFeature(g, gPyrDiv, gPyrSolid, q.x, q.y, q.z, k);
    }
    GroupMemoryBarrierWithGroupSync();
    uint cells = min(64u, g.cellCount > base ? g.cellCount - base : 0u);
    for (uint j = t; j < cells * F; j += 64u) gFeatures[base * F + j] = gsTile[j];
}
