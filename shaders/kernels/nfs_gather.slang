// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Training batch: row i = features / gradient of cell cynfsBatchCell(seed, i, N) (bit-exact with
// the CPU trainer's batchCell).

import cynnl;
import cynfs;

[[vk::binding(0, 0)]] RWStructuredBuffer<float> gFeatures;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> gGrad;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gBatchIn;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gBatchGrad;

struct PushConstants {
    uint seed;
    uint batch;
    uint cellCount;
    uint featureCount;
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint i = cynnlLinearThreadIndex(gid, gtid, 64u);
    if (i >= pc.batch) return;
    uint c = cynfsBatchCell(pc.seed, i, pc.cellCount);
    uint F = pc.featureCount;
    for (uint k = 0u; k < F; ++k) gBatchIn[i * F + k] = gFeatures[c * F + k];
    gBatchGrad[i] = gGrad[c];
}
