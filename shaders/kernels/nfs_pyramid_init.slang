// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Level 0 of the divergence pyramid: d / s (s = max |d| from gStats[slot], 0 in solids) and the
// solid indicator (mirrors buildDivergencePyramid).

import cynnl;
import cynfs;

[[vk::binding(0, 0)]] StructuredBuffer<CynfsGrid> gGrid;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gSolid;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gDiv;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gStats;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gPyrDiv;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> gPyrSolid;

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
    float s = asfloat(gStats[pc.statSlot]);
    float inv = s > 0.0 ? 1.0 / s : 0.0;
    bool solid = gSolid[c] != 0u;
    gPyrDiv[c] = solid ? 0.0 : gDiv[c] * inv;
    gPyrSolid[c] = solid ? 1.0 : 0.0;
}
