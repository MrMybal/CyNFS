// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Mode 2 output: trilinear upsampling of the decoded latent state (4 channels per latent cell) to
// the simulation grid, de-normalised: density >= 0 and cell-centred velocity (mirrors decodeLatentToGrid).

import cynnl;
import cynfs;

[[vk::binding(0, 0)]] StructuredBuffer<CynfsGrid> gGrid;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> gX;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gDensity;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gVelocity3;

struct PushConstants {
    uint lnx, lny, lnz;
    float densityScale;
    float velocityScale;
    uint pad0, pad1, pad2;
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    CynfsGrid g = gGrid[0];
    uint c = cynnlLinearThreadIndex(gid, gtid, 64u);
    if (c >= g.cellCount) return;
    uint3 q = cynfsUnflatten(c, uint3(g.nx, g.ny, g.nz));
    float sx = float(pc.lnx) / float(g.nx), sy = float(pc.lny) / float(g.ny), sz = float(pc.lnz) / float(g.nz);
    float3 gp = float3((float(q.x) + 0.5) * sx - 0.5, (float(q.y) + 0.5) * sy - 0.5, (float(q.z) + 0.5) * sz - 0.5);
    uint3 ld = uint3(pc.lnx, pc.lny, pc.lnz);
    gDensity[c] = max(0.0, cynfsTrilinear(gX, 0u, ld, gp, 4u, 0u) * pc.densityScale);
    gVelocity3[3u * c + 0u] = cynfsTrilinear(gX, 0u, ld, gp, 4u, 1u) * pc.velocityScale;
    gVelocity3[3u * c + 1u] = cynfsTrilinear(gX, 0u, ld, gp, 4u, 2u) * pc.velocityScale;
    gVelocity3[3u * c + 2u] = cynfsTrilinear(gX, 0u, ld, gp, 4u, 3u) * pc.velocityScale;
}
