// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Face velocities of one component: source velocity inside an emitter, otherwise
// += dt * 0.5 * (F_a + F_b) with F = buoyancy (+Y) + vorticity confinement (mirrors
// applySourcesAndForces). Domain-boundary faces are left to the boundary conditions.

import cynnl;
import cynfs;

[[vk::binding(0, 0)]] StructuredBuffer<CynfsGrid> gGrid;
[[vk::binding(1, 0)]] StructuredBuffer<CynfsSource> gSources;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> gSolid;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gDensity;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gTemperature;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> gVort;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> gFace;

struct PushConstants {
    uint component;
    uint pad0, pad1, pad2;
};
[[vk::push_constant]] PushConstants pc;

float vortMag(CynfsGrid g, uint x, uint y, uint z) { return gVort[4u * cynfsCell(g, x, y, z) + 3u]; }

float cellForce(CynfsGrid g, uint x, uint y, uint z, uint comp, bool confine) {
    uint c = cynfsCell(g, x, y, z);
    if (gSolid[c] != 0u) return 0.0;
    float f = 0.0;
    if (comp == 1u) {
        f += -g.buoyancyDensity * gDensity[c] + g.buoyancyTemperature * (gTemperature[c] - g.ambientTemperature);
    }
    if (confine) {
        uint x0 = x > 0u ? x - 1u : x, x1 = x + 1u < g.nx ? x + 1u : x;
        uint y0 = y > 0u ? y - 1u : y, y1 = y + 1u < g.ny ? y + 1u : y;
        uint z0 = z > 0u ? z - 1u : z, z1 = z + 1u < g.nz ? z + 1u : z;
        float gx = (vortMag(g, x1, y, z) - vortMag(g, x0, y, z)) / float(x1 - x0);
        float gy = (vortMag(g, x, y1, z) - vortMag(g, x, y0, z)) / float(y1 - y0);
        float gz = (vortMag(g, x, y, z1) - vortMag(g, x, y, z0)) / float(z1 - z0);
        float len = sqrt(gx * gx + gy * gy + gz * gz) + 1e-6;
        float nx = gx / len, ny = gy / len, nz = gz / len;
        float wx = gVort[4u * c + 0u], wy = gVort[4u * c + 1u], wz = gVort[4u * c + 2u];
        float fx = ny * wz - nz * wy, fy = nz * wx - nx * wz, fz = nx * wy - ny * wx;
        f += g.vorticityEpsilon * (comp == 0u ? fx : (comp == 1u ? fy : fz));
    }
    return f;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    CynfsGrid g = gGrid[0];
    uint comp = pc.component;
    uint3 size = cynfsFieldSize(g, comp);
    uint i = cynnlLinearThreadIndex(gid, gtid, 64u);
    if (i >= size.x * size.y * size.z) return;
    uint3 q = cynfsUnflatten(i, size);
    float3 p = float3(q) + cynfsFieldOrigin(comp);
    uint count = min(g.sourceCount, CYNFS_MAX_SOURCES);
    for (uint k = 0u; k < count; ++k) {
        CynfsSource s = gSources[k];
        if (cynfsInsideSource(s, p)) {
            gFace[i] = comp == 0u ? s.vx : (comp == 1u ? s.vy : s.vz);
            return;
        }
    }
    bool confine = (g.flags & CYNFS_FLAG_CONFINEMENT) != 0u;
    if (comp != 1u && !confine) return;
    uint n = comp == 0u ? g.nx : (comp == 1u ? g.ny : g.nz);
    uint idx = comp == 0u ? q.x : (comp == 1u ? q.y : q.z);
    if (idx == 0u || idx == n) return;
    uint ax = comp == 0u ? q.x - 1u : q.x, ay = comp == 1u ? q.y - 1u : q.y, az = comp == 2u ? q.z - 1u : q.z;
    float fa = cellForce(g, ax, ay, az, comp, confine);
    float fb = cellForce(g, q.x, q.y, q.z, comp, confine);
    gFace[i] = gFace[i] + g.dt * 0.5 * (fa + fb);
}
