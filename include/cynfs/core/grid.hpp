// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// MAC grid state and the discrete operators shared by every solver (CPU reference). The Slang
// kernels (shaders/public/cynfs.slang) implement exactly the same formulas.

#pragma once

#include "cynfs/core/types.hpp"

#include <span>
#include <vector>

namespace cynfs {

// Fluid state on a staggered MAC grid (see types.hpp for layouts).
struct FluidState {
    GridDims dims{};
    std::vector<float> u;           // x-faces
    std::vector<float> v;           // y-faces
    std::vector<float> w;           // z-faces
    std::vector<float> density;     // cells
    std::vector<float> temperature; // cells

    void resize(const GridDims& d);
    void clear();
    // True when dims == d and every array has the size d implies (a default-constructed state has
    // the default dims but empty arrays).
    [[nodiscard]] bool matches(const GridDims& d) const noexcept;
};

// True when every value is finite (no NaN, no infinity).
[[nodiscard]] bool isFinite(std::span<const float> values) noexcept;
[[nodiscard]] bool isFinite(const FluidState& s) noexcept;

// Solid cell ids: 0 = fluid, 1..kMaxObstacles = analytic obstacle index + 1, kUserSolidId = host mask.
struct ObstacleField {
    GridDims dims{};
    std::vector<uint32_t> solidId;
    std::vector<ObstacleDesc> obstacles;

    [[nodiscard]] bool solid(uint32_t cell) const noexcept { return solidId[cell] != 0u; }
};

// Rasterises the analytic obstacles (and an optional host mask, non-zero = solid) into `out`.
// InvalidArgument when an input cannot be used (validateObstacles, mask smaller than the grid); `out`
// is then filled without what was refused.
Status buildObstacleField(const GridDims& dims, std::span<const ObstacleDesc> obstacles,
                          std::span<const uint8_t> userMask, ObstacleField& out);
[[nodiscard]] bool pointInObstacle(const ObstacleDesc& o, float px, float py, float pz) noexcept;
// Rigid velocity of solid cell id (0 for kUserSolidId / fluid).
[[nodiscard]] Float3 solidVelocity(const ObstacleField& field, uint32_t id) noexcept;

// Poisson stencil of one fluid cell: bit i of fluidNeighbors is set when neighbour i (order -X,
// +X, -Y, +Y, -Z, +Z) is a fluid cell; diag counts the fluid neighbours plus the open-boundary
// ghosts (Dirichlet p = 0). Solid cells have diag = 0.
struct CellStencil {
    uint32_t fluidNeighbors = 0;
    uint32_t diag = 0;
};
[[nodiscard]] CellStencil cellStencil(const GridDims& dims, const ObstacleField& obstacles,
                                      uint32_t openMask, uint32_t x, uint32_t y, uint32_t z) noexcept;

// Precomputed stencils of every cell (solvers iterate on these).
struct PoissonSystem {
    GridDims dims{};
    std::vector<CellStencil> stencils;
    bool hasDirichlet = false; // at least one fluid cell touches an open face
    uint32_t fluidCells = 0;
};
void buildPoissonSystem(const GridDims& dims, const ObstacleField& obstacles, uint32_t openMask,
                        PoissonSystem& out);

// (A p)_i = diag_i p_i - sum_{fluid j} p_j for fluid cells, 0 for solid cells. Projection makes
// div(u) = d + A p, so the pressure solves A p = -d.
void applyPoisson(const PoissonSystem& sys, std::span<const float> p, std::span<float> out);
void applyPoisson(const PoissonSystem& sys, std::span<const double> p, std::span<double> out);

// Face boundary conditions: solid faces take the obstacle velocity, domain walls 0, inflow faces
// the inflow velocity. Open faces and fluid/fluid faces are left unchanged.
void enforceVelocityBoundaries(FluidState& s, const ObstacleField& obstacles, const DomainBoundary& boundary);
void zeroScalarsInSolids(FluidState& s, const ObstacleField& obstacles);

// Discrete divergence of the face velocities in fluid cells (0 in solid cells).
void computeDivergence(const FluidState& s, const ObstacleField& obstacles, std::span<float> div);
[[nodiscard]] DivergenceStats divergenceStats(std::span<const float> div, const ObstacleField& obstacles);

// u <- u - grad(p) on every face whose two sides are non-solid (open-boundary ghosts have p = 0).
void subtractPressureGradient(FluidState& s, const ObstacleField& obstacles, const DomainBoundary& boundary,
                              std::span<const float> p);

// Grid coordinate clamped to [0, size - 1]; NaN gives 0. std::clamp returns NaN for NaN, and the
// conversion of NaN to an index is undefined.
[[nodiscard]] inline float clampGridCoord(float g, uint32_t size) noexcept {
    const float last = float(size - 1u);
    return g > 0.0f ? (g < last ? g : last) : 0.0f;
}

// Trilinear interpolation of an array of dims (sx, sy, sz) at grid coordinates (sample i at
// coordinate i), clamped to the array (mirrors cynfsTrilinear in cynfs.slang).
[[nodiscard]] float trilinearSample(std::span<const float> a, uint32_t sx, uint32_t sy, uint32_t sz, float gx,
                                   float gy, float gz) noexcept;

// Interpolation (trilinear, clamped to the array) of the MAC components at a position in cells.
[[nodiscard]] float sampleU(const FluidState& s, std::span<const float> u, float px, float py, float pz) noexcept;
[[nodiscard]] float sampleV(const FluidState& s, std::span<const float> v, float px, float py, float pz) noexcept;
[[nodiscard]] float sampleW(const FluidState& s, std::span<const float> w, float px, float py, float pz) noexcept;
[[nodiscard]] float sampleCell(const GridDims& d, std::span<const float> c, float px, float py, float pz) noexcept;
[[nodiscard]] Float3 sampleVelocity(const FluidState& s, float px, float py, float pz) noexcept;

// Cell-centred velocity (average of the two faces of each axis), 3 floats per cell.
void cellCenteredVelocity(const FluidState& s, std::span<float> out3);
// Cell-centred vorticity (wx, wy, wz, |w|), 4 floats per cell, central differences of the
// cell-centred velocity (one-sided at the domain border).
void computeVorticity(const FluidState& s, std::span<float> out4);

} // namespace cynfs
