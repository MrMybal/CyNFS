// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Batch neural path, last pass: p = q * s * K from the network outputs of VkNetwork::recordInfer
// (q = [cellCount][1]), 0 in solid cells or when s = max |d| is 0. Same result as nfs_pressure_nn.

import cynnl;
import cynfs;

[[vk::binding(0, 0)]] StructuredBuffer<CynfsGrid> gGrid;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gSolid;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> gStats;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gQ;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gP;

struct PushConstants {
    float outputScale;
    uint statSlot;
    uint pad0, pad1;
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    CynfsGrid g = gGrid[0];
    uint c = cynnlLinearThreadIndex(gid, gtid, 64u);
    if (c >= g.cellCount) return;
    float s = asfloat(gStats[pc.statSlot]);
    if (!(s > 0.0) || gSolid[c] != 0u) {
        gP[c] = 0.0;
        return;
    }
    float p = gQ[c] * s * pc.outputScale;
    gP[c] = isfinite(p) ? p : 0.0;
}
