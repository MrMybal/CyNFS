// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// CyNFS neural pressure prediction, fused in one pass per cell: the 8 L + 4 features are read from
// the divergence pyramid and evaluated by the CyNNL MLP inline (cynnlEvalInline, FP16 path):
//   p = q * s * K   (s = max |d| from gStats[slot], K = PressureModelInfo::outputScale), 0 in solids.

import cynnl;
import cynfs;

[[vk::binding(0, 0)]] StructuredBuffer<CynfsGrid> gGrid;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gSolid;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> gStats;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gPyrDiv;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gPyrSolid;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> gP;
[[vk::binding(6, 0)]] StructuredBuffer<CynnlInlineEvalDesc> gEvalDesc;
[[vk::binding(7, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gEncSlices;
[[vk::binding(8, 0)]] StructuredBuffer<CynnlGridLevelDesc> gGridLevels;
[[vk::binding(9, 0)]] ByteAddressBuffer gEncParamsFp16;
[[vk::binding(10, 0)]] StructuredBuffer<CynnlLayerDesc> gMlpLayers;
[[vk::binding(11, 0)]] ByteAddressBuffer gMlpFp16;
[[vk::binding(12, 0)]] StructuredBuffer<CynnlCoopLayerMeta> gCoopLayers;
[[vk::binding(13, 0)]] ByteAddressBuffer gCoopWeights;
[[vk::binding(14, 0)]] ByteAddressBuffer gCoopBiases;

CynnlInlineBuffers cynfsNetwork() {
    CynnlInlineBuffers net;
    net.encodingSlices = gEncSlices;
    net.gridLevels = gGridLevels;
    net.encodingParamsFp16 = gEncParamsFp16;
    net.mlpLayers = gMlpLayers;
    net.mlpFp16 = gMlpFp16;
    net.coopLayers = gCoopLayers;
    net.coopWeights = gCoopWeights;
    net.coopBiases = gCoopBiases;
    return net;
}

struct PushConstants {
    float outputScale;
    uint networkId;
    uint statSlot;
    uint pad0;
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    CynfsGrid g = gGrid[0];
    uint c = cynnlLinearThreadIndex(gid, gtid, 64u);
    if (c >= g.cellCount) return;
    float s = asfloat(gStats[pc.statSlot]);
    if (!(s > 0.0) || gSolid[c] != 0u) {
        gP[c] = 0.0;
        return;
    }
    uint3 q = cynfsUnflatten(c, uint3(g.nx, g.ny, g.nz));
    float inVec[CYNNL_MAX_HIDDEN];
    for (uint k = 0u; k < CYNNL_MAX_HIDDEN; ++k) inVec[k] = 0.0;
    cynfsCellFeatures(g, gPyrDiv, gPyrSolid, q.x, q.y, q.z, inVec);
    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInline(gEvalDesc[0], pc.networkId, cynfsNetwork(), inVec, outVec);
    float p = outVec[0] * s * pc.outputScale;
    gP[c] = isfinite(p) ? p : 0.0;
}
