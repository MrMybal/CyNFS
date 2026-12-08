// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Mode 2 PCA decoder on the latent grid: x = mean + B^T z (S = 4 latent cells, K components).

import cynnl;
import cynfs;

[[vk::binding(0, 0)]] RWStructuredBuffer<float> gMean;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> gBasis;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gZ;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gX;

struct PushConstants {
    uint stateSize;
    uint latentDim;
    uint pad0, pad1;
};
[[vk::push_constant]] PushConstants pc;

groupshared float sZ[64];

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint K = min(pc.latentDim, 64u);
    if (gtid.x < K) sZ[gtid.x] = gZ[gtid.x];
    GroupMemoryBarrierWithGroupSync();
    uint s = cynnlLinearThreadIndex(gid, gtid, 64u);
    if (s >= pc.stateSize) return;
    float acc = gMean[s];
    for (uint k = 0u; k < K; ++k) acc += sZ[k] * gBasis[k * pc.stateSize + s];
    gX[s] = acc;
}
