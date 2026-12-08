// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Rasterises the analytic obstacles (and the host mask) into the cell solid ids
// (mirrors buildObstacleField): 0 fluid, i + 1 obstacle i, 255 host mask.

import cynnl;
import cynfs;

[[vk::binding(0, 0)]] StructuredBuffer<CynfsGrid> gGrid;
[[vk::binding(1, 0)]] StructuredBuffer<CynfsObstacle> gObstacles;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> gUserMask;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gSolid;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    CynfsGrid g = gGrid[0];
    uint c = cynnlLinearThreadIndex(gid, gtid, 64u);
    if (c >= g.cellCount) return;
    uint id = 0u;
    if ((g.flags & CYNFS_FLAG_USER_MASK) != 0u && gUserMask[c] != 0u) {
        id = CYNFS_USER_SOLID;
    } else {
        uint3 q = cynfsUnflatten(c, uint3(g.nx, g.ny, g.nz));
        float3 p = float3(float(q.x) + 0.5, float(q.y) + 0.5, float(q.z) + 0.5);
        uint count = min(g.obstacleCount, CYNFS_MAX_OBSTACLES);
        for (uint i = 0u; i < count; ++i) {
            if (cynfsPointInObstacle(gObstacles[i], p)) {
                id = i + 1u;
                break;
            }
        }
    }
    gSolid[c] = id;
}
