// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Mode 2 latent step (mirrors latentStep), one thread:
//   in = [z / zStd, controls];  z <- clamp(z + dStd * stepper(in), zMin - m R, zMax + m R).
// gLatentStats = [zMin K][zMax K][zStd K][dStd K].

import cynnl;
import cynfs;

[[vk::binding(0, 0)]] RWStructuredBuffer<float> gLatentStats;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> gZ;
[[vk::binding(2, 0)]] StructuredBuffer<CynnlInlineEvalDesc> gEvalDesc;
[[vk::binding(3, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gEncSlices;
[[vk::binding(4, 0)]] StructuredBuffer<CynnlGridLevelDesc> gGridLevels;
[[vk::binding(5, 0)]] ByteAddressBuffer gEncParamsFp16;
[[vk::binding(6, 0)]] StructuredBuffer<CynnlLayerDesc> gMlpLayers;
[[vk::binding(7, 0)]] ByteAddressBuffer gMlpFp16;
[[vk::binding(8, 0)]] StructuredBuffer<CynnlCoopLayerMeta> gCoopLayers;
[[vk::binding(9, 0)]] ByteAddressBuffer gCoopWeights;
[[vk::binding(10, 0)]] ByteAddressBuffer gCoopBiases;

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
    uint latentDim;
    uint networkId;
    float clampMargin;
    float pad0;
    float controls[8];
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint K = min(pc.latentDim, CYNNL_MAX_HIDDEN - 6u);
    float inVec[CYNNL_MAX_HIDDEN];
    for (uint k = 0u; k < CYNNL_MAX_HIDDEN; ++k) inVec[k] = 0.0;
    for (uint k = 0u; k < K; ++k) inVec[k] = gZ[k] / gLatentStats[2u * K + k];
    for (uint j = 0u; j < 6u; ++j) inVec[K + j] = pc.controls[j];
    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInline(gEvalDesc[0], pc.networkId, cynfsNetwork(), inVec, outVec);
    for (uint k = 0u; k < K; ++k) {
        float zMin = gLatentStats[k], zMax = gLatentStats[K + k];
        float range = zMax - zMin;
        float lo = zMin - pc.clampMargin * range, hi = zMax + pc.clampMargin * range;
        float zn = gZ[k] + gLatentStats[3u * K + k] * outVec[k];
        gZ[k] = isfinite(zn) ? clamp(zn, lo, hi) : clamp(gZ[k], lo, hi);
    }
}
