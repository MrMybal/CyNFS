// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Level l of the divergence pyramid: mean of the existing 2x2x2 children of level l - 1.

import cynnl;
import cynfs;

[[vk::binding(0, 0)]] StructuredBuffer<CynfsGrid> gGrid;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> gPyrDiv;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gPyrSolid;

struct PushConstants {
    uint level;
    uint pad0, pad1, pad2;
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    CynfsGrid g = gGrid[0];
    uint4 src = g.levelDims[pc.level - 1u];
    uint4 dst = g.levelDims[pc.level];
    uint i = cynnlLinearThreadIndex(gid, gtid, 64u);
    if (i >= dst.x * dst.y * dst.z) return;
    uint3 q = cynfsUnflatten(i, dst.xyz);
    float sd = 0.0, ss = 0.0;
    uint n = 0u;
    [ForceUnroll]
    for (uint k = 0u; k < 8u; ++k) {
        uint cx = 2u * q.x + (k & 1u), cy = 2u * q.y + ((k >> 1u) & 1u), cz = 2u * q.z + (k >> 2u);
        if (cx >= src.x || cy >= src.y || cz >= src.z) continue;
        uint si = src.w + cx + src.x * (cy + src.y * cz);
        sd += gPyrDiv[si];
        ss += gPyrSolid[si];
        ++n;
    }
    gPyrDiv[dst.w + i] = sd / float(n);
    gPyrSolid[dst.w + i] = ss / float(n);
}
