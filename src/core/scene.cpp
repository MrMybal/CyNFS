// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "cynfs/core/scene.hpp"

#include <algorithm>
#include <cmath>

namespace cynfs {

namespace {
constexpr float kTwoPi = 6.28318530717958647692f;
}

const char* scenePresetName(ScenePreset p) noexcept {
    switch (p) {
    case ScenePreset::RisingPlume: return "plume";
    case ScenePreset::MovingObstacle: return "obstacle";
    case ScenePreset::PlumeAroundObstacle: return "plume-obstacle";
    }
    return "unknown";
}

SimParams defaultSimParams(ScenePreset preset) {
    SimParams p{};
    p.dt = 0.5f;
    p.advection = AdvectionScheme::MacCormack;
    p.jacobiOmega = 0.8f;
    switch (preset) {
    case ScenePreset::RisingPlume:
    case ScenePreset::PlumeAroundObstacle:
        p.buoyancyDensity = 0.04f;
        p.buoyancyTemperature = 0.25f;
        p.temperatureDissipation = 0.08f;
        p.densityDissipation = 0.005f;
        p.velocityDissipation = 0.01f;
        p.vorticityEpsilon = 0.12f;
        break;
    case ScenePreset::MovingObstacle:
        p.buoyancyDensity = 0.0f;
        p.buoyancyTemperature = 0.0f;
        p.temperatureDissipation = 0.1f;
        p.densityDissipation = 0.01f;
        p.velocityDissipation = 0.0f;
        p.vorticityEpsilon = 0.08f;
        break;
    }
    return p;
}

SceneFrame evaluateScene(const SceneParams& prm, const GridDims& d, double time) {
    SceneFrame f{};
    const float nx = float(d.nx), ny = float(d.ny), nz = float(d.nz);
    const float minDim = std::min({nx, ny, nz});
    const float w = kTwoPi / std::max(prm.obstaclePeriod, 1e-3f);
    const float phase = float(double(w) * time) + prm.obstaclePhase;
    f.controls.inflow = prm.inflow;
    f.controls.windX = prm.windX;
    f.controls.windZ = prm.windZ;

    switch (prm.preset) {
    case ScenePreset::RisingPlume:
    case ScenePreset::PlumeAroundObstacle: {
        f.boundary.faces = {BoundaryType::Wall, BoundaryType::Wall, BoundaryType::Wall,
                            BoundaryType::Open, BoundaryType::Wall, BoundaryType::Wall};
        SourceDesc s{};
        s.centerX = 0.5f * nx;
        s.centerY = std::max(2.5f, 0.12f * ny);
        s.centerZ = 0.5f * nz;
        s.radius = std::max(1.6f, 0.09f * minDim);
        s.density = 1.0f * prm.inflow;
        s.temperature = 1.0f * prm.inflow;
        s.velX = prm.windX;
        s.velY = 1.0f * prm.inflow;
        s.velZ = prm.windZ;
        f.sources.push_back(s);
        if (prm.preset == ScenePreset::PlumeAroundObstacle) {
            ObstacleDesc o{};
            o.shape = static_cast<uint32_t>(ObstacleShape::Sphere);
            const float amp = prm.obstacleAmplitude * nx;
            o.centerX = 0.5f * nx + amp * std::sin(phase);
            o.centerY = 0.5f * ny;
            o.centerZ = 0.5f * nz;
            o.sizeX = o.sizeY = o.sizeZ = std::max(2.0f, 0.12f * minDim);
            o.velX = amp * w * std::cos(phase);
            f.obstacles.push_back(o);
            f.controls.obstacleX = o.centerX / nx;
            f.controls.obstacleY = o.centerY / ny;
            f.controls.obstacleZ = o.centerZ / nz;
        }
        break;
    }
    case ScenePreset::MovingObstacle: {
        f.boundary.faces = {BoundaryType::Inflow, BoundaryType::Open, BoundaryType::Wall,
                            BoundaryType::Wall, BoundaryType::Wall, BoundaryType::Wall};
        f.boundary.inflowVelocity = {1.0f * prm.inflow, 0.0f, 0.0f};
        ObstacleDesc o{};
        o.shape = static_cast<uint32_t>(ObstacleShape::CylinderZ);
        const float amp = prm.obstacleAmplitude * ny;
        o.centerX = 0.3f * nx;
        o.centerY = 0.5f * ny + amp * std::sin(phase);
        o.centerZ = 0.5f * nz;
        o.sizeX = o.sizeY = o.sizeZ = std::max(2.0f, 0.1f * ny);
        o.velY = amp * w * std::cos(phase);
        f.obstacles.push_back(o);
        // Smoke tracer upstream of the cylinder.
        SourceDesc s{};
        s.centerX = 0.1f * nx;
        s.centerY = 0.5f * ny;
        s.centerZ = 0.5f * nz;
        s.radius = std::max(1.6f, 0.12f * minDim);
        s.density = 1.0f;
        s.temperature = 0.0f;
        s.velX = 1.0f * prm.inflow;
        s.velY = 0.0f;
        s.velZ = prm.windZ;
        f.sources.push_back(s);
        f.controls.obstacleX = o.centerX / nx;
        f.controls.obstacleY = o.centerY / ny;
        f.controls.obstacleZ = o.centerZ / nz;
        break;
    }
    }
    return f;
}

} // namespace cynfs
