// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "cynfs/core/types.hpp"

#include <cmath>
#include <initializer_list>
#include <string>

namespace cynfs {

namespace {

bool finite(std::initializer_list<float> values) noexcept {
    for (float v : values) {
        if (!std::isfinite(v)) return false;
    }
    return true;
}

} // namespace

Status validateDims(const GridDims& d) {
    auto ok = [](uint32_t n) { return n >= kMinGridDim && n <= kMaxGridDim; };
    if (!ok(d.nx) || !ok(d.ny) || !ok(d.nz)) {
        return Status::error(StatusCode::InvalidArgument,
                             "grid dimensions must be in [" + std::to_string(kMinGridDim) + ", " +
                                 std::to_string(kMaxGridDim) + "]");
    }
    if (d.faceCount() >= (1ull << 31)) {
        return Status::error(StatusCode::InvalidArgument, "grid too large");
    }
    return Status::success();
}

Status validateSources(std::span<const SourceDesc> sources) {
    if (sources.size() > kMaxSources) {
        return Status::error(StatusCode::InvalidArgument, std::to_string(sources.size()) + " sources, at most " +
                                                              std::to_string(kMaxSources));
    }
    for (size_t i = 0; i < sources.size(); ++i) {
        const SourceDesc& s = sources[i];
        if (s.enabled != 0u && !finite({s.centerX, s.centerY, s.centerZ, s.radius, s.density, s.temperature, s.velX,
                                        s.velY, s.velZ})) {
            return Status::error(StatusCode::InvalidArgument, "source " + std::to_string(i) + " has a non-finite value");
        }
    }
    return Status::success();
}

Status validateObstacles(std::span<const ObstacleDesc> obstacles) {
    if (obstacles.size() > kMaxObstacles) {
        return Status::error(StatusCode::InvalidArgument, std::to_string(obstacles.size()) + " obstacles, at most " +
                                                              std::to_string(kMaxObstacles));
    }
    for (size_t i = 0; i < obstacles.size(); ++i) {
        const ObstacleDesc& o = obstacles[i];
        if (o.shape > static_cast<uint32_t>(ObstacleShape::Box)) {
            return Status::error(StatusCode::InvalidArgument, "obstacle " + std::to_string(i) + " has an unknown shape");
        }
        if (!finite({o.centerX, o.centerY, o.centerZ, o.sizeX, o.sizeY, o.sizeZ, o.velX, o.velY, o.velZ})) {
            return Status::error(StatusCode::InvalidArgument, "obstacle " + std::to_string(i) + " has a non-finite value");
        }
    }
    return Status::success();
}

Status validateBoundary(const DomainBoundary& b) {
    if (!finite({b.inflowVelocity.x, b.inflowVelocity.y, b.inflowVelocity.z})) {
        return Status::error(StatusCode::InvalidArgument, "the inflow velocity is not finite");
    }
    return Status::success();
}

Status validateParams(const SimParams& p) {
    if (!finite({p.dt, p.buoyancyDensity, p.buoyancyTemperature, p.ambientTemperature, p.vorticityEpsilon,
                 p.densityDissipation, p.temperatureDissipation, p.velocityDissipation, p.jacobiOmega})) {
        return Status::error(StatusCode::InvalidArgument, "the simulation parameters have a non-finite value");
    }
    for (float k : {p.densityDissipation, p.temperatureDissipation, p.velocityDissipation}) {
        const float decay = 1.0f / (1.0f + p.dt * k);
        if (!std::isfinite(decay) || !(decay > 0.0f)) {
            return Status::error(StatusCode::InvalidArgument, "dt * dissipation gives no finite positive decay factor");
        }
    }
    return Status::success();
}

const char* pressureSolverName(PressureSolver s) noexcept {
    switch (s) {
    case PressureSolver::Jacobi: return "jacobi";
    case PressureSolver::RedBlackGaussSeidel: return "rbgs";
    case PressureSolver::Pcg: return "pcg";
    case PressureSolver::Neural: return "neural";
    }
    return "unknown";
}

const char* neuralPresetName(NeuralPreset p) noexcept {
    switch (p) {
    case NeuralPreset::Tiny: return "tiny";
    case NeuralPreset::Balanced: return "balanced";
    }
    return "unknown";
}

uint32_t neuralPresetWidth(NeuralPreset p) noexcept {
    return p == NeuralPreset::Tiny ? 16u : 32u;
}

} // namespace cynfs
