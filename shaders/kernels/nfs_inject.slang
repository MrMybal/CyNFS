// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Scalar injection of the spherical sources: density / temperature = max(current, source).

import cynnl;
import cynfs;

[[vk::binding(0, 0)]] StructuredBuffer<CynfsGrid> gGrid;
[[vk::binding(1, 0)]] StructuredBuffer<CynfsSource> gSources;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> gSolid;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gDensity;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gTemperature;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    CynfsGrid g = gGrid[0];
    uint c = cynnlLinearThreadIndex(gid, gtid, 64u);
    if (c >= g.cellCount || gSolid[c] != 0u) return;
    uint3 q = cynfsUnflatten(c, uint3(g.nx, g.ny, g.nz));
    float3 p = float3(float(q.x) + 0.5, float(q.y) + 0.5, float(q.z) + 0.5);
    float d = gDensity[c], t = gTemperature[c];
    uint count = min(g.sourceCount, CYNFS_MAX_SOURCES);
    for (uint i = 0u; i < count; ++i) {
        CynfsSource s = gSources[i];
        if (cynfsInsideSource(s, p)) {
            d = max(d, s.density);
            t = max(t, s.temperature);
        }
    }
    gDensity[c] = d;
    gTemperature[c] = t;
}
