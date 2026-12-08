// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// u = u* - grad p on the faces of one component (mirrors subtractPressureGradient): interior
// faces between two fluid cells, and open domain faces (ghost p = 0) next to a fluid cell.

import cynnl;
import cynfs;

[[vk::binding(0, 0)]] StructuredBuffer<CynfsGrid> gGrid;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gSolid;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gP;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gFace;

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
    uint3 q = cynfsUnflatten(i, size);
    uint idx = comp == 0u ? q.x : (comp == 1u ? q.y : q.z);
    uint n = comp == 0u ? g.nx : (comp == 1u ? g.ny : g.nz);
    uint3 qa = q;
    if (comp == 0u) qa.x -= 1u;
    else if (comp == 1u) qa.y -= 1u;
    else qa.z -= 1u;
    float pa = 0.0, pb = 0.0;
    bool ok = false;
    if (idx > 0u && idx < n) {
        uint a = cynfsCell(g, qa.x, qa.y, qa.z), b = cynfsCell(g, q.x, q.y, q.z);
        ok = gSolid[a] == 0u && gSolid[b] == 0u;
        pa = gP[a];
        pb = gP[b];
    } else if (idx == 0u) {
        uint b = cynfsCell(g, q.x, q.y, q.z);
        ok = ((g.openMask >> (comp * 2u)) & 1u) != 0u && gSolid[b] == 0u;
        pb = gP[b];
    } else {
        uint a = cynfsCell(g, qa.x, qa.y, qa.z);
        ok = ((g.openMask >> (comp * 2u + 1u)) & 1u) != 0u && gSolid[a] == 0u;
        pa = gP[a];
    }
    if (ok) gFace[i] = gFace[i] - (pb - pa);
}
