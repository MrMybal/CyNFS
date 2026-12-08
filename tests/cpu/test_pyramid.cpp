// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "cynfs/core/pyramid.hpp"

#include <doctest/doctest.h>

#include <cmath>
#include <vector>

using namespace cynfs;

TEST_CASE("pyramid: levels are means of their existing children, normalised by max |d|") {
    const GridDims d{9, 8, 5};
    ObstacleField obs;
    ObstacleDesc o{};
    o.shape = static_cast<uint32_t>(ObstacleShape::Box);
    o.centerX = 1.5f;
    o.centerY = 1.5f;
    o.centerZ = 1.5f;
    o.sizeX = o.sizeY = o.sizeZ = 0.6f;
    buildObstacleField(d, std::span<const ObstacleDesc>(&o, 1), {}, obs);
    std::vector<float> div(d.cellCount());
    cynnl::Rng rng(3);
    for (float& v : div) v = rng.nextUniform(-2.0f, 2.0f);
    DivergencePyramid pyr;
    buildDivergencePyramid(div, obs, 4, pyr);
    REQUIRE(pyr.layout.levels == 4u);
    CHECK(pyr.layout.info[1].dims == GridDims{5, 4, 3});
    CHECK(pyr.layout.info[2].dims == GridDims{3, 2, 2});
    CHECK(pyr.layout.info[3].dims == GridDims{2, 1, 1});
    CHECK(pyr.scale == doctest::Approx(divergenceScale(div, obs)));
    // Level 0: normalised divergence, 0 and solid = 1 in the obstacle cell.
    const uint32_t solidCell = d.cell(1, 1, 1);
    CHECK(obs.solidId[solidCell] == 1u);
    CHECK(pyr.divergence[solidCell] == 0.0f);
    CHECK(pyr.solid[solidCell] == 1.0f);
    float maxN = 0.0f;
    for (size_t c = 0; c < d.cellCount(); ++c) maxN = std::max(maxN, std::fabs(pyr.divergence[c]));
    CHECK(maxN == doctest::Approx(1.0f));
    // Level 1, coarse cell (4, 3, 2) has a single child (8, 6..7, 4): mean of 2 children.
    const auto& l1 = pyr.layout.info[1];
    const float expect = 0.5f * (pyr.divergence[d.cell(8, 6, 4)] + pyr.divergence[d.cell(8, 7, 4)]);
    CHECK(pyr.divergence[l1.offset + l1.dims.cell(4, 3, 2)] == doctest::Approx(expect));
    // Coarse cell (0,0,0) of level 1 contains the obstacle: solid fraction 1/8.
    CHECK(pyr.solid[l1.offset + l1.dims.cell(0, 0, 0)] == doctest::Approx(0.125f));
}

TEST_CASE("pyramid: feature layout (8L + 4) and exact level-0 samples") {
    const GridDims d{8, 8, 8};
    DomainBoundary b{}; // walls, +Y open
    ObstacleField obs;
    buildObstacleField(d, {}, {}, obs);
    std::vector<float> div(d.cellCount());
    for (size_t c = 0; c < div.size(); ++c) div[c] = float(int(c % 7) - 3);
    DivergencePyramid pyr;
    buildDivergencePyramid(div, obs, 4, pyr);
    const uint32_t F = featureCount(4);
    CHECK(F == 36u);
    std::vector<float> feats(d.cellCount() * F);
    computeFeatures(pyr, b, feats);
    const uint32_t x = 3, y = 4, z = 5;
    const float* f = feats.data() + size_t(d.cell(x, y, z)) * F;
    // Level 0 samples are the cell and its 6 neighbours.
    CHECK(f[0] == doctest::Approx(pyr.divergence[d.cell(x, y, z)]));
    CHECK(f[1] == doctest::Approx(pyr.divergence[d.cell(x - 1, y, z)]));
    CHECK(f[2] == doctest::Approx(pyr.divergence[d.cell(x + 1, y, z)]));
    CHECK(f[3] == doctest::Approx(pyr.divergence[d.cell(x, y - 1, z)]));
    CHECK(f[4] == doctest::Approx(pyr.divergence[d.cell(x, y + 1, z)]));
    CHECK(f[5] == doctest::Approx(pyr.divergence[d.cell(x, y, z - 1)]));
    CHECK(f[6] == doctest::Approx(pyr.divergence[d.cell(x, y, z + 1)]));
    // Solid fractions are 0, boundary proximities follow their definitions.
    for (uint32_t l = 0; l < 4; ++l) CHECK(f[28 + l] == 0.0f);
    const float dOpen = 8.0f - 4.5f;
    CHECK(f[32] == doctest::Approx(dOpen / (dOpen + 16.0f)));
    CHECK(f[33] == doctest::Approx(3.5f / (3.5f + 8.0f)));  // x: min(3.5, 4.5)
    CHECK(f[34] == doctest::Approx(4.5f / (4.5f + 8.0f)));  // y: only the -Y wall
    CHECK(f[35] == doctest::Approx(2.5f / (2.5f + 8.0f)));  // z: min(5.5, 2.5)
    // Features are linear in the divergence (normalisation by max |d| removes the magnitude).
    std::vector<float> div2(div);
    for (float& v : div2) v *= 7.0f;
    DivergencePyramid pyr2;
    buildDivergencePyramid(div2, obs, 4, pyr2);
    std::vector<float> feats2(feats.size());
    computeFeatures(pyr2, b, feats2);
    for (size_t i = 0; i < feats.size(); ++i) CHECK(feats2[i] == doctest::Approx(feats[i]).epsilon(1e-5));
}
