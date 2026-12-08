// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "test_helpers.hpp"

#include "cynfs/core/pressure.hpp"

#include <doctest/doctest.h>

#include <numeric>

using namespace cynfs;
using namespace cynfs_test;

namespace {

// Random face velocities with a sphere obstacle, boundary conditions applied.
void randomState(FluidState& s, const ObstacleField& obs, const DomainBoundary& b, uint64_t seed) {
    cynnl::Rng rng(seed);
    for (auto* arr : {&s.u, &s.v, &s.w}) {
        for (float& x : *arr) x = rng.nextUniform(-1.0f, 1.0f);
    }
    enforceVelocityBoundaries(s, obs, b);
}

} // namespace

TEST_CASE("solver: PCG reference projection is divergence-free (< 1e-4) with obstacles and open faces") {
    const GridDims d{20, 18, 16};
    for (int variant = 0; variant < 3; ++variant) {
        DomainBoundary b{};
        if (variant == 1) {
            b.faces = {BoundaryType::Inflow, BoundaryType::Open, BoundaryType::Wall, BoundaryType::Wall,
                       BoundaryType::Wall, BoundaryType::Wall};
            b.inflowVelocity = {0.7f, 0.0f, 0.0f};
        } else if (variant == 2) {
            b.faces.fill(BoundaryType::Wall); // closed box: singular system, consistent after BCs
        }
        ObstacleDesc o{};
        o.centerX = 9.0f;
        o.centerY = 8.0f;
        o.centerZ = 7.5f;
        o.sizeX = 3.5f;
        o.velY = 0.4f;
        ObstacleField obs;
        buildObstacleField(d, std::span<const ObstacleDesc>(&o, 1), {}, obs);
        FluidState s;
        s.resize(d);
        randomState(s, obs, b, 17 + variant);
        PoissonSystem sys;
        buildPoissonSystem(d, obs, b.openMask(), sys);
        CHECK(sys.hasDirichlet == (variant != 2));
        std::vector<float> div(d.cellCount()), p(d.cellCount());
        computeDivergence(s, obs, div);
        const DivergenceStats before = divergenceStats(div, obs);
        CHECK(before.maxAbs > 0.5);
        const PressureSolveResult r = solvePcg(sys, div, p, PcgOptions{1e-9, 5000});
        CHECK(r.relativeResidual < 1e-8);
        subtractPressureGradient(s, obs, b, p);
        enforceVelocityBoundaries(s, obs, b);
        computeDivergence(s, obs, div);
        const DivergenceStats after = divergenceStats(div, obs);
        INFO("variant " << variant << " max|div| " << after.maxAbs);
        if (variant == 2) {
            // A closed box with a moving obstacle is only solvable up to the net flux of the
            // obstacle faces; the mean-free part must vanish.
            double mean = 0.0;
            uint32_t n = 0;
            for (size_t c = 0; c < div.size(); ++c) {
                if (obs.solidId[c] == 0u) {
                    mean += div[c];
                    ++n;
                }
            }
            mean /= n;
            double dev = 0.0;
            for (size_t c = 0; c < div.size(); ++c) {
                if (obs.solidId[c] == 0u) dev = std::max(dev, std::fabs(div[c] - mean));
            }
            CHECK(dev < 1e-4);
        } else {
            CHECK(after.maxAbs < 1e-4);
        }
    }
}

TEST_CASE("solver: Jacobi and Red-Black GS reduce the residual monotonically, slower than PCG") {
    const GridDims d{16, 16, 16};
    DomainBoundary b{};
    ObstacleField obs;
    buildObstacleField(d, {}, {}, obs);
    FluidState s;
    s.resize(d);
    randomState(s, obs, b, 5);
    PoissonSystem sys;
    buildPoissonSystem(d, obs, b.openMask(), sys);
    std::vector<float> div(d.cellCount()), p(d.cellCount(), 0.0f), scratch(d.cellCount());
    computeDivergence(s, obs, div);
    double prev = 1.0;
    for (uint32_t it : {4u, 16u, 60u}) {
        std::fill(p.begin(), p.end(), 0.0f);
        const double r = solveJacobi(sys, div, p, scratch, it, 0.8f).relativeResidual;
        CHECK(r < prev);
        prev = r;
    }
    std::fill(p.begin(), p.end(), 0.0f);
    const double gs = solveRedBlackGaussSeidel(sys, div, p, 60).relativeResidual;
    CHECK(gs < prev); // Gauss-Seidel converges faster than damped Jacobi
    std::fill(p.begin(), p.end(), 0.0f);
    CHECK(solvePcg(sys, div, p).relativeResidual < 1e-6);
}

TEST_CASE("solver: rising plume with the PCG reference stays divergence-free every step") {
    SceneParams sc{};
    sc.preset = ScenePreset::RisingPlume;
    auto sr = makeSceneSession(sc, {24, 32, 24}, PressureSolver::Pcg);
    REQUIRE(sr.ok());
    CpuNfsSession& s = sr.value();
    for (int i = 0; i < 30; ++i) {
        REQUIRE(runScene(s, sc, 1).ok());
        CHECK(s.lastStats().after.maxAbs < 1e-4);
    }
    double total = std::accumulate(s.state().density.begin(), s.state().density.end(), 0.0);
    CHECK(total > 10.0);           // smoke was emitted
    CHECK(s.state().v[s.state().dims.vIndex(12, 10, 12)] > 0.05f); // and rises
}

TEST_CASE("solver: mass of a closed box is conserved by MacCormack advection + projection") {
    // Classic conservation test: a smoke blob carried by a solid-body rotation (divergence-free,
    // no buoyancy) in a closed box. MacCormack + PCG projection keeps the total density within 1%.
    // (Semi-Lagrangian advection is not conservative: a buoyant plume slamming into a closed ceiling
    // loses ~10% in 60 steps; see README "Known limitations".)
    const GridDims d{24, 24, 24};
    CpuSessionDesc desc{};
    desc.dims = d;
    desc.boundary.faces.fill(BoundaryType::Wall);
    desc.params = defaultSimParams(ScenePreset::RisingPlume);
    desc.params.densityDissipation = 0.0f;
    desc.params.temperatureDissipation = 0.0f;
    desc.params.velocityDissipation = 0.0f;
    desc.params.buoyancyDensity = 0.0f;
    desc.params.buoyancyTemperature = 0.0f;
    desc.params.vorticityEpsilon = 0.0f;
    desc.solver = PressureSolver::Pcg;
    auto sr = CpuNfsSession::create(desc);
    REQUIRE(sr.ok());
    CpuNfsSession& s = sr.value();
    FluidState& st = s.mutableState();
    for (uint32_t z = 0; z < d.nz; ++z) {
        for (uint32_t y = 0; y < d.ny; ++y) {
            for (uint32_t x = 0; x < d.nx; ++x) {
                const float dx = float(x) + 0.5f - 12.0f, dy = float(y) + 0.5f - 9.0f, dz = float(z) + 0.5f - 12.0f;
                st.density[d.cell(x, y, z)] = std::exp(-(dx * dx + dy * dy + dz * dz) / 18.0f);
            }
        }
        for (uint32_t y = 0; y < d.ny; ++y) {
            for (uint32_t x = 0; x <= d.nx; ++x) st.u[d.uIndex(x, y, z)] = -(float(y) + 0.5f - 12.0f) * 0.15f;
        }
        for (uint32_t y = 0; y <= d.ny; ++y) {
            for (uint32_t x = 0; x < d.nx; ++x) st.v[d.vIndex(x, y, z)] = (float(x) + 0.5f - 12.0f) * 0.15f;
        }
    }
    const double m0 = std::accumulate(st.density.begin(), st.density.end(), 0.0);
    for (int i = 0; i < 60; ++i) {
        REQUIRE(s.step().ok());
        CHECK(s.lastStats().after.maxAbs < 1e-4);
    }
    const double m1 = std::accumulate(s.state().density.begin(), s.state().density.end(), 0.0);
    INFO("mass " << m0 << " -> " << m1);
    CHECK(std::fabs(m1 - m0) / m0 < 0.01);
}

TEST_CASE("grid: a default-constructed FluidState does not match the default dims (empty arrays)") {
    // Regression: buffers were only resized when dims differed, and GridDims defaults to 32^3.
    const GridDims d{};
    FluidState empty;
    CHECK(empty.dims == d);
    CHECK_FALSE(empty.matches(d));
    FluidState src;
    src.resize(d);
    CHECK(src.matches(d));
    FluidState dst, hat, tilde;
    advectState(src, dst, SimParams{}, hat, tilde);
    CHECK(dst.matches(d));
    CHECK(hat.matches(d));
    CHECK(tilde.matches(d));
}
