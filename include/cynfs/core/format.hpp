// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// .cynfs model files (format version 1). Little-endian, no Vulkan in cynfs::core.
//
//   Header (64 bytes)
//     char  magic[8]        "CYNFS\0\r\n"
//     u32   formatVersion   1
//     u32   flags           bit 0: pressure model present, bit 1: latent model present
//     u32   sectionCount
//     u32   headerSize      64
//     u64   totalFileSize
//     u32   payloadCrc32    CRC32 (IEEE) of bytes [headerSize, totalFileSize)
//     u32   headerCrc32     CRC32 of bytes [0, 36)
//     u8    reserved[24]    zero
//   Section table (sectionCount x 32 bytes)
//     char tag[4]; u32 flags; u64 offset (64-byte aligned); u64 byteSize; u32 crc32; u32 reserved
//   Sections
//     PINF  PressureModelInfoBlob (64 bytes)
//     PNET  .cynnl bytes of the pressure predictor (CyNNL serializeNetwork, EMA included)
//     LINF  LatentModelInfoBlob (64 bytes); f32 at offset 28 = transitionDt since 0.2, 0 before
//     LMEA  float[S]          mean state
//     LBAS  float[K * S]      PCA basis rows
//     LSTA  float[5 * K]      eigenvalues, zMin, zMax, zStd, dStd
//     LNET  .cynnl bytes of the latent stepper
//
// Every section CRC and both header CRCs are verified on load (StatusCode::ChecksumMismatch).

#pragma once

#include "cynfs/core/latent.hpp"
#include "cynfs/core/pyramid.hpp"
#include "cynfs/core/types.hpp"

#include "cynnl/core/network.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace cynfs {

inline constexpr uint32_t kCynfsFormatVersion = 1u;

struct PressureModelInfo {
    uint32_t pyramidLevels = kDefaultPyramidLevels;
    NeuralPreset preset = NeuralPreset::Balanced;
    float outputScale = 1.0f;          // K: p = q * s * K
    uint32_t defaultPolishIterations = 4;
    float divergenceWeight = 0.05f;    // lambda_div used in training (information)
    GridDims trainedDims{32, 32, 32};  // information

};

struct NfsModel {
    bool hasPressure = false;
    PressureModelInfo pressure{};
    cynnl::CpuNetwork pressureNet;

    bool hasLatent = false;
    LatentModelInfo latent{};
    LatentBasis basis{};
    cynnl::CpuNetwork stepper;
};

// Network configurations used by CyNFS (Identity encoding, ReLU MLP, LossType::External for the
// pressure predictor trained with host gradients; L2 for the latent stepper).
[[nodiscard]] cynnl::NetworkConfig makePressureNetworkConfig(NeuralPreset preset, uint32_t pyramidLevels,
                                                             uint64_t seed = 42, float learningRate = 2e-3f);
[[nodiscard]] cynnl::NetworkConfig makeLatentStepperConfig(uint32_t latentDim, uint32_t hiddenWidth = 64,
                                                           uint64_t seed = 7, float learningRate = 1e-3f);

// InvalidArgument when a part of the model cannot be used (dimensions, values that are not finite,
// invalid statistics). Loading, saving and the sessions call it.
[[nodiscard]] Status validateModel(const NfsModel& model);

[[nodiscard]] Result<std::vector<uint8_t>> serializeModel(const NfsModel& model);
[[nodiscard]] Result<NfsModel> deserializeModel(std::span<const uint8_t> bytes);
// Atomic: writes another file, then renames it over `path`. When the save fails, the previous file is
// still there.
[[nodiscard]] Status saveModel(const NfsModel& model, const std::filesystem::path& path);
[[nodiscard]] Result<NfsModel> loadModel(const std::filesystem::path& path);

} // namespace cynfs
