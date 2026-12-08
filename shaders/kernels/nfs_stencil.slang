// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Poisson stencil of every cell (mirrors cellStencil): fluid neighbours + Dirichlet ghosts.

import cynnl;
import cynfs;

[[vk::binding(0, 0)]] StructuredBuffer<CynfsGrid> gGrid;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gSolid;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> gStencil;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    CynfsGrid g = gGrid[0];
    uint c = cynnlLinearThreadIndex(gid, gtid, 64u);
    if (c >= g.cellCount) return;
    if (gSolid[c] != 0u) {
        gStencil[c] = 0u;
        return;
    }
    uint3 q = cynfsUnflatten(c, uint3(g.nx, g.ny, g.nz));
    uint sxy = g.nx * g.ny;
    uint nb = 0u, diag = 0u;
    bool inside[6] = { q.x > 0u, q.x + 1u < g.nx, q.y > 0u, q.y + 1u < g.ny, q.z > 0u, q.z + 1u < g.nz };
    int delta[6] = { -1, 1, -int(g.nx), int(g.nx), -int(sxy), int(sxy) };
    [ForceUnroll]
    for (uint bit = 0u; bit < 6u; ++bit) {
        if (inside[bit]) {
            if (gSolid[uint(int(c) + delta[bit])] == 0u) {
                nb |= 1u << bit;
                ++diag;
            }
        } else if (((g.openMask >> bit) & 1u) != 0u) {
            ++diag;
        }
    }
    gStencil[c] = nb | (diag << 8u);
}
