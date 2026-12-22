// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Neutral, engine-agnostic types of CyNFS (Cy Neural Fluid Simulation).
//
// Conventions (identical on the CPU reference and in the Slang kernels):
//   - Grid units: one cell has edge length 1. Positions are in cell units, cell (x, y, z) covers
//     [x, x+1) x [y, y+1) x [z, z+1); its center is (x+0.5, y+0.5, z+0.5). +Y is "up" (buoyancy).
//     The host maps its own world units (centimetres, metres...) into cell units.
//   - Time: dt in the host's time unit; velocities are in cells per time unit.
//   - Staggered MAC grid: U (x-faces) has (nx+1) * ny * nz values, V (y-faces) nx * (ny+1) * nz,
//     W (z-faces) nx * ny * (nz+1). Cell-centred scalars (density, temperature, pressure,
//     divergence, obstacle mask) have nx * ny * nz values.
//   - Linear index: x fastest, then y, then z (x + sx * (y + sy * z) with (sx, sy) the array dims).
//   - Pressure is "kinematic and dt-scaled": u = u* - grad(p) (no 1/rho, no dt factor).

#pragma once

#include "cynnl/core/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace cynfs {

using cynnl::Result;
using cynnl::Status;
using cynnl::StatusCode;

struct Float3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

struct GridDims {
    uint32_t nx = 32;
    uint32_t ny = 32;
    uint32_t nz = 32;

    [[nodiscard]] constexpr uint64_t cellCount() const noexcept { return uint64_t(nx) * ny * nz; }
    [[nodiscard]] constexpr uint64_t uCount() const noexcept { return uint64_t(nx + 1) * ny * nz; }
    [[nodiscard]] constexpr uint64_t vCount() const noexcept { return uint64_t(nx) * (ny + 1) * nz; }
    [[nodiscard]] constexpr uint64_t wCount() const noexcept { return uint64_t(nx) * ny * (nz + 1); }
    [[nodiscard]] constexpr uint64_t faceCount() const noexcept { return uCount() + vCount() + wCount(); }
    [[nodiscard]] constexpr uint32_t cell(uint32_t x, uint32_t y, uint32_t z) const noexcept {
        return x + nx * (y + ny * z);
    }
    [[nodiscard]] constexpr uint32_t uIndex(uint32_t x, uint32_t y, uint32_t z) const noexcept {
        return x + (nx + 1) * (y + ny * z);
    }
    [[nodiscard]] constexpr uint32_t vIndex(uint32_t x, uint32_t y, uint32_t z) const noexcept {
        return x + nx * (y + (ny + 1) * z);
    }
    [[nodiscard]] constexpr uint32_t wIndex(uint32_t x, uint32_t y, uint32_t z) const noexcept {
        return x + nx * (y + ny * z);
    }
    friend constexpr bool operator==(const GridDims&, const GridDims&) = default;
};

inline constexpr uint32_t kMinGridDim = 4u;
inline constexpr uint32_t kMaxGridDim = 512u;
[[nodiscard]] Status validateDims(const GridDims& dims);

// Domain faces, in this order everywhere (bit i of the open mask = face i).
enum class DomainFace : uint32_t { NegX = 0, PosX = 1, NegY = 2, PosY = 3, NegZ = 4, PosZ = 5 };

enum class BoundaryType : uint32_t {
    Wall = 0,   // solid, no-through-flow (Neumann pressure)
    Open = 1,   // free outflow (Dirichlet p = 0 in the ghost cell)
    Inflow = 2  // prescribed normal velocity = inflowVelocity component (Neumann pressure)
};

struct DomainBoundary {
    std::array<BoundaryType, 6> faces{BoundaryType::Wall, BoundaryType::Wall, BoundaryType::Wall,
                                      BoundaryType::Open, BoundaryType::Wall, BoundaryType::Wall};
    Float3 inflowVelocity{};

    [[nodiscard]] uint32_t openMask() const noexcept {
        uint32_t m = 0;
        for (uint32_t i = 0; i < 6; ++i) {
            if (faces[i] == BoundaryType::Open) m |= 1u << i;
        }
        return m;
    }
    [[nodiscard]] uint32_t inflowMask() const noexcept {
        uint32_t m = 0;
        for (uint32_t i = 0; i < 6; ++i) {
            if (faces[i] == BoundaryType::Inflow) m |= 1u << i;
        }
        return m;
    }
};

// Analytic solid obstacles (rasterised into the cell mask every step).
enum class ObstacleShape : uint32_t { Sphere = 0, CylinderZ = 1, Box = 2 };

inline constexpr uint32_t kMaxObstacles = 8u;
inline constexpr uint32_t kMaxSources = 8u;
// Mask value of solid cells coming from the host's own obstacle mask (no analytic velocity).
inline constexpr uint32_t kUserSolidId = 255u;

// 48 bytes, mirrored by the Slang struct CynfsObstacle (scalar layout).
struct ObstacleDesc {
    uint32_t shape = static_cast<uint32_t>(ObstacleShape::Sphere);
    float centerX = 0.0f, centerY = 0.0f, centerZ = 0.0f;
    float sizeX = 4.0f, sizeY = 4.0f, sizeZ = 4.0f; // radius (sphere: sizeX; cylinder: sizeX) or box half extents
    float velX = 0.0f, velY = 0.0f, velZ = 0.0f;    // rigid translation velocity (cells / time unit)
    uint32_t pad0 = 0, pad1 = 0;
};
static_assert(sizeof(ObstacleDesc) == 48);

// 48 bytes, mirrored by the Slang struct CynfsSource (scalar layout). Spherical emitter.
struct SourceDesc {
    float centerX = 0.0f, centerY = 0.0f, centerZ = 0.0f;
    float radius = 3.0f;
    float density = 1.0f;     // cells inside: density = max(density, this)
    float temperature = 1.0f; // cells inside: temperature = max(temperature, this)
    float velX = 0.0f, velY = 0.0f, velZ = 0.0f; // faces inside: velocity set to this
    uint32_t enabled = 1;
    uint32_t pad0 = 0, pad1 = 0;
};
static_assert(sizeof(SourceDesc) == 48);

enum class AdvectionScheme : uint32_t { SemiLagrangian = 0, MacCormack = 1 };

struct SimParams {
    float dt = 0.5f;
    float buoyancyDensity = 0.05f;    // downward force per unit density
    float buoyancyTemperature = 0.6f; // upward force per unit (T - ambient)
    float ambientTemperature = 0.0f;
    float vorticityEpsilon = 0.0f;    // vorticity confinement strength (0 = off)
    float densityDissipation = 0.0f;  // per time unit: x *= 1 / (1 + dt * k)
    float temperatureDissipation = 0.05f;
    float velocityDissipation = 0.0f;
    AdvectionScheme advection = AdvectionScheme::MacCormack;
    float jacobiOmega = 0.8f;         // damped Jacobi weight (polish and baseline Jacobi)
};

// Checks of the values a host gives to a session (CPU and GPU): InvalidArgument when a float that
// would be read is NaN or infinite, when there are more than kMaxSources / kMaxObstacles entries
// (disabled ones included) or when the shape of an obstacle is unknown. The setters of the sessions call them and keep the previous
// value when one is refused.
[[nodiscard]] Status validateSources(std::span<const SourceDesc> sources); // disabled sources are not read
[[nodiscard]] Status validateObstacles(std::span<const ObstacleDesc> obstacles);
[[nodiscard]] Status validateBoundary(const DomainBoundary& boundary);
// Also refuses a dissipation whose decay factor 1 / (1 + dt * k) is not finite and positive.
[[nodiscard]] Status validateParams(const SimParams& params);

// Pressure projection methods.
enum class PressureSolver : uint32_t {
    Jacobi = 0,           // damped Jacobi, `iterations` sweeps from p = 0
    RedBlackGaussSeidel = 1,
    Pcg = 2,              // Jacobi-preconditioned conjugate gradient (CPU reference, ground truth)
    Neural = 3            // CyNFS: neural prediction + `polishIterations` Jacobi sweeps
};

[[nodiscard]] const char* pressureSolverName(PressureSolver s) noexcept;

enum class SimMode : uint32_t {
    NeuralPressureProjection = 0, // Mode 1: exact Eulerian simulation, neural Poisson solve
    NeuralLatentFluid = 1         // Mode 2: reduced latent dynamics + decoder
};

enum class NeuralPreset : uint32_t {
    Tiny = 0,     // 2 x 16 hidden
    Balanced = 1  // 2 x 32 hidden
};

[[nodiscard]] const char* neuralPresetName(NeuralPreset p) noexcept;
[[nodiscard]] uint32_t neuralPresetWidth(NeuralPreset p) noexcept;

// Statistics of one simulation step / pressure solve.
// maxAbs and rms are NaN or infinite when the divergence of a fluid cell is.
struct DivergenceStats {
    double maxAbs = 0.0;
    double rms = 0.0;
    uint32_t fluidCells = 0;
};

struct StepStats {
    DivergenceStats before;   // divergence of u* (after advection)
    DivergenceStats after;    // divergence after projection
    uint32_t solverIterations = 0;
    double solverResidual = 0.0;
    double divergenceScale = 0.0; // max |div u*| (neural input normalisation)
};

} // namespace cynfs
