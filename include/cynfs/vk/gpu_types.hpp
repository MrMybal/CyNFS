// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// C++ mirrors of the structures of shaders/public/cynfs.slang (scalar layout).

#pragma once

#include "cynfs/core/pyramid.hpp"
#include "cynfs/core/types.hpp"

#include <array>
#include <cstdint>
#include <span>

namespace cynfs::vk {

inline constexpr uint32_t kGpuFlagUserMask = 1u;
inline constexpr uint32_t kGpuFlagConfinement = 2u;

// Mirrors CynfsGrid (192 bytes).
struct GpuGrid {
    uint32_t nx = 0, ny = 0, nz = 0, cellCount = 0;
    uint32_t openMask = 0, inflowMask = 0, obstacleCount = 0, sourceCount = 0;
    float inflowX = 0.0f, inflowY = 0.0f, inflowZ = 0.0f, dt = 0.0f;
    float buoyancyDensity = 0.0f, buoyancyTemperature = 0.0f, ambientTemperature = 0.0f, vorticityEpsilon = 0.0f;
    float decayVelocity = 1.0f, decayDensity = 1.0f, decayTemperature = 1.0f, jacobiOmega = 0.8f;
    uint32_t levels = 0, flags = 0, pad0 = 0, pad1 = 0;
    std::array<std::array<uint32_t, 4>, kMaxPyramidLevels> levelDims{}; // (nx, ny, nz, offset)
};
static_assert(sizeof(GpuGrid) == 192, "GpuGrid must match CynfsGrid (192 bytes)");

// The scene block a session / trainer writes with vkCmdUpdateBuffer each step:
//   [0, 192)    GpuGrid
//   [256, 640)  ObstacleDesc[8]   (CynfsObstacle)
//   [768, 1152) SourceDesc[8]     (CynfsSource)
inline constexpr uint64_t kSceneGridOffset = 0;
inline constexpr uint64_t kSceneObstacleOffset = 256;
inline constexpr uint64_t kSceneSourceOffset = 768;
inline constexpr uint64_t kSceneBytes = 1152;

struct GpuScene {
    GpuGrid grid{};
    uint8_t pad0[kSceneObstacleOffset - sizeof(GpuGrid)]{};
    std::array<ObstacleDesc, kMaxObstacles> obstacles{};
    uint8_t pad1[kSceneSourceOffset - kSceneObstacleOffset - sizeof(ObstacleDesc) * kMaxObstacles]{};
    std::array<SourceDesc, kMaxSources> sources{};
};
static_assert(sizeof(GpuScene) == kSceneBytes, "GpuScene layout");

// What a step leaves in VkNfsSession::statsBuffer().
struct GpuStepStats {
    float maxDivergenceBefore = 0.0f; // max |div| over the fluid cells before / after the projection;
    float maxDivergenceAfter = 0.0f;  // NaN or infinite when a cell is
    uint32_t nonFinite = 0;           // 1: a speed, density or temperature is not finite after the step
    uint32_t reserved = 0;
};
static_assert(sizeof(GpuStepStats) == 16, "GpuStepStats: 4 words");
// OutOfRange when the state of the session is no longer usable: see VkNfsSession::reset().
[[nodiscard]] Status checkStepStats(const GpuStepStats& stats);

// Fills the grid block from the simulation description (decay factors 1 / (1 + dt k), pyramid
// layout of `levels` levels; levels = 0 leaves the pyramid empty).
[[nodiscard]] GpuGrid makeGpuGrid(const GridDims& dims, const DomainBoundary& boundary, const SimParams& params,
                                  uint32_t levels, uint32_t obstacleCount, uint32_t sourceCount, bool userMask);

// InvalidArgument when the scene does not fit (validateObstacles, validateSources).
[[nodiscard]] Result<GpuScene> makeGpuScene(const GridDims& dims, const DomainBoundary& boundary, const SimParams& params,
                                            uint32_t levels, std::span<const ObstacleDesc> obstacles,
                                            std::span<const SourceDesc> sources, bool userMask);

} // namespace cynfs::vk
