// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Procedural test / training scenes (grid units). Every scene is a pure function of time, so the
// CPU reference, the GPU session, the trainer and the benchmark replay exactly the same frames.

#pragma once

#include "cynfs/core/latent.hpp"
#include "cynfs/core/types.hpp"

#include <vector>

namespace cynfs {

enum class ScenePreset : uint32_t {
    RisingPlume = 0,         // hot smoke plume rising in a box open at +Y
    MovingObstacle = 1,      // wind tunnel (-X inflow, +X open) around an oscillating cylinder (von Karman street)
    PlumeAroundObstacle = 2  // rising plume deflected by a moving sphere, open at +Y
};

[[nodiscard]] const char* scenePresetName(ScenePreset p) noexcept;

struct SceneParams {
    ScenePreset preset = ScenePreset::RisingPlume;
    float inflow = 1.0f;           // source / inflow strength multiplier
    float windX = 0.0f;            // horizontal velocity given to the emitted smoke
    float windZ = 0.0f;
    float obstacleAmplitude = 0.12f; // fraction of the domain
    float obstaclePeriod = 40.0f;    // time units
    float obstaclePhase = 0.0f;
};

struct SceneFrame {
    DomainBoundary boundary{};
    std::vector<SourceDesc> sources;
    std::vector<ObstacleDesc> obstacles;
    LatentControls controls{};
};

[[nodiscard]] SceneFrame evaluateScene(const SceneParams& params, const GridDims& dims, double time);

// Default simulation parameters tuned for the scenes (dt = 0.5).
[[nodiscard]] SimParams defaultSimParams(ScenePreset preset);

} // namespace cynfs
