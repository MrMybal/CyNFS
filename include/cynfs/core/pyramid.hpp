// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Multi-scale 3D divergence pyramid and per-cell features of the neural pressure predictor.
//
// Normalisation: s = max |d| over fluid cells. Level 0 holds d / s (0 in solid cells) and the solid
// indicator; level l (l >= 1) holds, per coarse cell, the mean of its existing 2x2x2 children of
// level l-1 (dims ceil(n / 2^l)). Both pyramids are stored level after level in one array.
//
// Features of cell (x, y, z), in this order (featureCount(L) = 8 L + 4 floats):
//   for l in 0..L-1: 7 trilinear samples of the divergence level l at p_l = (c + 0.5) / 2^l
//                    (c = cell index) and p_l +- 1 coarse cell along X, Y, Z
//                    (order: centre, -X, +X, -Y, +Y, -Z, +Z), clamped to the level;
//   for l in 0..L-1: 1 trilinear sample of the solid fraction at p_l;
//   1 open-boundary proximity  dOpen / (dOpen + 16) (dOpen = distance in cells from the cell
//                              centre to the nearest open domain face, 1e6 when there is none);
//   3 wall proximities         dw / (dw + 8) per axis (dw = distance to the nearest wall or
//                              inflow domain face on that axis, 1e6 when both are open).
// The network predicts q = p / (s * outputScale).

#pragma once

#include "cynfs/core/grid.hpp"

#include <span>
#include <vector>

namespace cynfs {

inline constexpr uint32_t kDefaultPyramidLevels = 4u;
inline constexpr uint32_t kMaxPyramidLevels = 6u;

[[nodiscard]] constexpr uint32_t featureCount(uint32_t levels) noexcept { return 8u * levels + 4u; }

struct PyramidLevelInfo {
    GridDims dims{};
    uint64_t offset = 0; // first element of the level in the concatenated array
};

struct PyramidLayout {
    uint32_t levels = 0;
    std::vector<PyramidLevelInfo> info;
    uint64_t totalCells = 0;
};
[[nodiscard]] PyramidLayout makePyramidLayout(const GridDims& dims, uint32_t levels);

struct DivergencePyramid {
    PyramidLayout layout;
    std::vector<float> divergence; // normalised d / s, all levels
    std::vector<float> solid;      // solid fraction, all levels
    float scale = 0.0f;            // s = max |d| over fluid cells
};

// Max |d| over fluid cells.
[[nodiscard]] float divergenceScale(std::span<const float> div, const ObstacleField& obstacles);

void buildDivergencePyramid(std::span<const float> div, const ObstacleField& obstacles, uint32_t levels,
                            DivergencePyramid& out);

// Features of every cell, [cell][featureCount(levels)] (solid cells included: their prediction
// is ignored). Uses the pyramid's own level count.
void computeFeatures(const DivergencePyramid& pyr, const DomainBoundary& boundary, std::span<float> features);
// Features of one cell.
void computeCellFeatures(const DivergencePyramid& pyr, const DomainBoundary& boundary, uint32_t x, uint32_t y,
                         uint32_t z, std::span<float> out);

// Trilinear sample of level `level` of a concatenated pyramid array at a position in level cells.
[[nodiscard]] float samplePyramidLevel(const PyramidLayout& layout, std::span<const float> data, uint32_t level,
                                       float px, float py, float pz) noexcept;

// Distance features (open / walls) of the cell centre (x+0.5, y+0.5, z+0.5).
void boundaryProximityFeatures(const GridDims& dims, const DomainBoundary& boundary, uint32_t x, uint32_t y,
                               uint32_t z, float out4[4]) noexcept;

} // namespace cynfs
