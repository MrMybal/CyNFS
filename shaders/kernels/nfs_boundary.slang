// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Boundary conditions: prescribed faces of component 0..2 (walls, inflow, solid velocities,
// mirrors enforceVelocityBoundaries); component 3 zeroes the scalars inside solids.

import cynnl;
import cynfs;

[[vk::binding(0, 0)]] StructuredBuffer<CynfsGrid> gGrid;
[[vk::binding(1, 0)]] StructuredBuffer<CynfsObstacle> gObstacles;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> gSolid;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gU;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gV;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> gW;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> gDensity;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> gTemperature;

struct PushConstants {
    uint component;
    uint pad0, pad1, pad2;
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    CynfsGrid g = gGrid[0];
    uint comp = pc.component;
    uint3 size = cynfsFieldSize(g, comp);
    uint i = cynnlLinearThreadIndex(gid, gtid, 64u);
    if (i >= size.x * size.y * size.z) return;
    if (comp == 3u) {
        if (gSolid[i] != 0u) {
            gDensity[i] = 0.0;
            gTemperature[i] = 0.0;
        }
        return;
    }
    uint3 q = cynfsUnflatten(i, size);
    uint idx = comp == 0u ? q.x : (comp == 1u ? q.y : q.z);
    uint n = comp == 0u ? g.nx : (comp == 1u ? g.ny : g.nz);
    bool aIn = idx > 0u, bIn = idx < n;
    uint3 qa = q;
    if (comp == 0u) qa.x -= 1u;
    else if (comp == 1u) qa.y -= 1u;
    else qa.z -= 1u;
    uint a = aIn ? cynfsCell(g, qa.x, qa.y, qa.z) : 0u;
    uint b = bIn ? cynfsCell(g, q.x, q.y, q.z) : 0u;
    float value;
    if (cynfsPrescribedFace(g, gObstacles, gSolid, comp, aIn, a, bIn, b, value)) {
        if (comp == 0u) gU[i] = value;
        else if (comp == 1u) gV[i] = value;
        else gW[i] = value;
    }
}
