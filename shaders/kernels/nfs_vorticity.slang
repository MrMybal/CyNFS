// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Vorticity (wx, wy, wz, |w|) of the cell-centred velocity (mirrors computeVorticity).

import cynnl;
import cynfs;

[[vk::binding(0, 0)]] StructuredBuffer<CynfsGrid> gGrid;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> gU;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gV;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gW;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gVort;

float3 cellVel(CynfsGrid g, uint x, uint y, uint z) {
    return float3(0.5 * (gU[cynfsUIndex(g, x, y, z)] + gU[cynfsUIndex(g, x + 1u, y, z)]),
                  0.5 * (gV[cynfsVIndex(g, x, y, z)] + gV[cynfsVIndex(g, x, y + 1u, z)]),
                  0.5 * (gW[cynfsWIndex(g, x, y, z)] + gW[cynfsWIndex(g, x, y, z + 1u)]));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    CynfsGrid g = gGrid[0];
    uint c = cynnlLinearThreadIndex(gid, gtid, 64u);
    if (c >= g.cellCount) return;
    uint3 q = cynfsUnflatten(c, uint3(g.nx, g.ny, g.nz));
    uint x = q.x, y = q.y, z = q.z;
    uint x0 = x > 0u ? x - 1u : x, x1 = x + 1u < g.nx ? x + 1u : x;
    uint y0 = y > 0u ? y - 1u : y, y1 = y + 1u < g.ny ? y + 1u : y;
    uint z0 = z > 0u ? z - 1u : z, z1 = z + 1u < g.nz ? z + 1u : z;
    float ix = 1.0 / float(x1 - x0), iy = 1.0 / float(y1 - y0), iz = 1.0 / float(z1 - z0);
    float3 vx0 = cellVel(g, x0, y, z), vx1 = cellVel(g, x1, y, z);
    float3 vy0 = cellVel(g, x, y0, z), vy1 = cellVel(g, x, y1, z);
    float3 vz0 = cellVel(g, x, y, z0), vz1 = cellVel(g, x, y, z1);
    float wx = (vy1.z - vy0.z) * iy - (vz1.y - vz0.y) * iz;
    float wy = (vz1.x - vz0.x) * iz - (vx1.z - vx0.z) * ix;
    float wz = (vx1.y - vx0.y) * ix - (vy1.x - vy0.x) * iy;
    gVort[4u * c + 0u] = wx;
    gVort[4u * c + 1u] = wy;
    gVort[4u * c + 2u] = wz;
    gVort[4u * c + 3u] = sqrt(wx * wx + wy * wy + wz * wz);
}
