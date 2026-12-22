// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "test_helpers.hpp"

#include "cynfs/core/pressure.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <doctest/doctest.h>

#include <limits>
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

// A closed room (shell of solid cells 5..15) cut in two air pockets by a plate moving up: one
// pocket loses volume, the other gains some, as when a door or a piston closes.
struct ClosedRoom {
    GridDims dims{24, 24, 24};
    std::vector<uint8_t> mask;
    ObstacleDesc plate{};

    ClosedRoom() : mask(dims.cellCount(), 0u) {
        for (uint32_t z = 5; z <= 15; ++z) {
            for (uint32_t y = 5; y <= 15; ++y) {
                for (uint32_t x = 5; x <= 15; ++x) {
                    if (!inside(x, y, z)) mask[dims.cell(x, y, z)] = 1u;
                }
            }
        }
        plate.shape = 2u; // box
        plate.centerX = plate.centerZ = 10.5f;
        plate.centerY = 10.0f;
        plate.sizeX = plate.sizeZ = 4.4f;
        plate.sizeY = 0.6f;
        plate.velY = 0.5f;
    }
    static bool inside(uint32_t x, uint32_t y, uint32_t z) {
        const auto in = [](uint32_t a) { return a >= 6u && a <= 14u; };
        return in(x) && in(y) && in(z);
    }
    // Largest divergence outside of the room.
    double maxDivergenceOutside(const FluidState& s, const ObstacleField& obs) const {
        std::vector<float> div(dims.cellCount());
        computeDivergence(s, obs, div);
        double m = 0.0;
        for (uint32_t z = 0; z < dims.nz; ++z) {
            for (uint32_t y = 0; y < dims.ny; ++y) {
                for (uint32_t x = 0; x < dims.nx; ++x) {
                    if (!inside(x, y, z)) m = std::max(m, double(std::fabs(div[dims.cell(x, y, z)])));
                }
            }
        }
        return m;
    }
};

} // namespace

TEST_CASE("solver: B2: PCG solves around a sealed pocket that changes volume") {
    // The pockets have no exact solution (their divergence has a mean). It used to make the whole
    // solution blow up: relative residual 1e8, divergence 1e8 outside of the room.
    const ClosedRoom room;
    const GridDims d = room.dims;
    for (bool openDomain : {true, false}) {
        DomainBoundary b{};
        b.faces.fill(openDomain ? BoundaryType::Open : BoundaryType::Wall);
        ObstacleField obs;
        buildObstacleField(d, std::span<const ObstacleDesc>(&room.plate, 1), room.mask, obs);
        FluidState s;
        s.resize(d);
        randomState(s, obs, b, 23);
        PoissonSystem sys;
        buildPoissonSystem(d, obs, b.openMask(), sys);
        std::vector<float> div(d.cellCount()), p(d.cellCount());
        computeDivergence(s, obs, div);
        // Mean divergence of each pocket: what no pressure can remove.
        double sum[2] = {0.0, 0.0};
        uint32_t cells[2] = {0u, 0u};
        const auto forPocketCells = [&](auto&& fn) {
            for (uint32_t c = 0; c < d.cellCount(); ++c) {
                const uint32_t x = c % d.nx, y = (c / d.nx) % d.ny, z = c / (d.nx * d.ny);
                if (ClosedRoom::inside(x, y, z) && obs.solidId[c] == 0u) fn(c, float(y) + 0.5f > room.plate.centerY ? 1 : 0);
            }
        };
        forPocketCells([&](uint32_t c, int k) { sum[k] += div[c]; ++cells[k]; });
        REQUIRE(cells[0] > 0u);
        REQUIRE(cells[1] > 0u);
        CHECK(std::fabs(sum[0] / cells[0]) > 0.05);
        CHECK(std::fabs(sum[1] / cells[1]) > 0.05);

        const PressureSolveResult r = solvePcg(sys, div, p, PcgOptions{1e-9, 5000});
        CHECK(r.relativeResidual < 1e-8);
        subtractPressureGradient(s, obs, b, p);
        enforceVelocityBoundaries(s, obs, b);
        CHECK(room.maxDivergenceOutside(s, obs) < 1e-4);
        computeDivergence(s, obs, div);
        double worst = 0.0;
        forPocketCells([&](uint32_t c, int k) { worst = std::max(worst, std::fabs(div[c] - sum[k] / cells[k])); });
        CHECK(worst < 1e-4); // only the mean is left, spread evenly
    }
}

TEST_CASE("solver: the PCG gives the same bits with any number of threads") {
    const GridDims d{32, 30, 28};
    ObstacleField obs;
    buildObstacleField(d, {}, {}, obs);
    FluidState s;
    s.resize(d);
    randomState(s, obs, DomainBoundary{}, 5);
    PoissonSystem sys;
    buildPoissonSystem(d, obs, DomainBoundary{}.openMask(), sys);
    std::vector<float> div(d.cellCount()), first(d.cellCount()), p(d.cellCount());
    computeDivergence(s, obs, div);
    cynnl::setThreadCount(1);
    const PressureSolveResult ref = solvePcg(sys, div, first);
    for (uint32_t threads : {2u, 3u, 8u}) {
        cynnl::setThreadCount(threads);
        const PressureSolveResult r = solvePcg(sys, div, p);
        CHECK(r.iterations == ref.iterations);
        CHECK(r.relativeResidual == ref.relativeResidual);
        CHECK(p == first);
    }
    cynnl::setThreadCount(0);
}

TEST_CASE("solver: B2: a pressure that cannot be solved is reported") {
    const GridDims d{6, 5, 4};
    ObstacleField obs;
    buildObstacleField(d, {}, {}, obs);
    PoissonSystem sys;
    buildPoissonSystem(d, obs, 63u, sys);
    std::vector<float> div(d.cellCount(), 0.0f), p(d.cellCount(), 5.0f);
    CHECK_FALSE(solvePcg(sys, div, p).diverged);
    div[7] = 1.0f;
    const PressureSolveResult good = solvePcg(sys, div, p);
    CHECK_FALSE(good.diverged);
    CHECK(good.relativeResidual < 1e-7);
    for (float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        div[9] = bad;
        CHECK(solvePcg(sys, div, p).diverged);
        CHECK(maxAbs(p) == 0.0f); // the best known solution, not NaN
    }
    // Not a Poisson matrix (diagonal too small, so not positive): the conjugate gradient goes
    // astray, and what it returns is never worse than p = 0.
    div[9] = 0.5f;
    for (CellStencil& s : sys.stencils) s.diag = std::max(1u, s.diag / 3u);
    const PressureSolveResult lost = solvePcg(sys, div, p);
    CHECK(lost.diverged);
    CHECK(allFinite(p));
    CHECK(poissonRelativeResidual(sys, div, p) <= 1.0 + 1e-6);

    // A session finishes the step without that pressure and says so.
    SceneParams sc{};
    auto sr = makeSceneSession(sc, {12, 12, 12}, PressureSolver::Pcg);
    REQUIRE(sr.ok());
    REQUIRE(runScene(sr.value(), sc, 2).ok());
    sr.value().mutableState().density[0] = std::numeric_limits<float>::infinity();
    CHECK(sr.value().step().code == StatusCode::OutOfRange);
    CHECK(sr.value().frame() == 3u);
    sr.value().reset();
    CHECK(runScene(sr.value(), sc, 2).ok());
}

TEST_CASE("solver: B2: a session keeps its speeds when a plate moves in a closed room") {
    ClosedRoom room;
    SceneParams sc{};
    auto sr = makeSceneSession(sc, room.dims, PressureSolver::Pcg);
    REQUIRE(sr.ok());
    CpuNfsSession& s = sr.value();
    REQUIRE(s.setUserObstacleMask(room.mask).ok());
    for (int i = 0; i < 10; ++i) {
        SceneFrame f = evaluateScene(sc, room.dims, s.time());
        f.obstacles.assign(1, room.plate);
        REQUIRE(applyScene(s, f).ok());
        REQUIRE(s.step().ok());
        CHECK(s.lastStats().solverResidual < 1e-6);
        CHECK(maxAbs(s.state().v) < 5.0f);
        CHECK(room.maxDivergenceOutside(s.state(), s.obstacles()) < 1e-4);
        room.plate.centerY += room.plate.velY * s.params().dt;
    }
}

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

TEST_CASE("solver: O1: the advection gives the bits of the textbook MacCormack scheme") {
    // The library shares the backtraces between passes and quantities; this reference computes them
    // again for each one, quantity after quantity.
    SceneParams sc{};
    sc.preset = ScenePreset::PlumeAroundObstacle;
    auto sr = makeSceneSession(sc, {14, 18, 11}, PressureSolver::Jacobi, 20);
    REQUIRE(sr.ok());
    REQUIRE(runScene(sr.value(), sc, 12).ok());
    const FluidState src = sr.value().state();
    const GridDims d = src.dims;
    SimParams prm{};
    prm.velocityDissipation = 0.1f;
    prm.densityDissipation = 0.2f;
    using Field = std::vector<float> FluidState::*;
    struct Item {
        Field field;
        uint32_t sx, sy, sz;
        float ox, oy, oz;
        float dissipation;
    };
    const Item items[] = {
        {&FluidState::u, d.nx + 1, d.ny, d.nz, 0.0f, 0.5f, 0.5f, prm.velocityDissipation},
        {&FluidState::v, d.nx, d.ny + 1, d.nz, 0.5f, 0.0f, 0.5f, prm.velocityDissipation},
        {&FluidState::w, d.nx, d.ny, d.nz + 1, 0.5f, 0.5f, 0.0f, prm.velocityDissipation},
        {&FluidState::density, d.nx, d.ny, d.nz, 0.5f, 0.5f, 0.5f, prm.densityDissipation},
        {&FluidState::temperature, d.nx, d.ny, d.nz, 0.5f, 0.5f, 0.5f, prm.temperatureDissipation},
    };
    for (float dt : {0.5f, 7.0f}) { // 7: backtraces leave the grid
        prm.dt = dt;
        FluidState mac, sl, hat, tilde;
        prm.advection = AdvectionScheme::MacCormack;
        advectState(src, mac, prm, hat, tilde);
        prm.advection = AdvectionScheme::SemiLagrangian;
        advectState(src, sl, prm, hat, tilde);
        for (const Item& it : items) {
            const std::vector<float>& a = src.*(it.field);
            const float decay = 1.0f / (1.0f + dt * it.dissipation);
            const auto origin = [&](uint32_t x, uint32_t y, uint32_t z, float step) { // grid coordinates
                const float px = float(x) + it.ox, py = float(y) + it.oy, pz = float(z) + it.oz;
                const Float3 v1 = sampleVelocity(src, px, py, pz);
                const Float3 v2 = sampleVelocity(src, px - 0.5f * step * v1.x, py - 0.5f * step * v1.y,
                                                 pz - 0.5f * step * v1.z);
                return Float3{px - step * v2.x - it.ox, py - step * v2.y - it.oy, pz - step * v2.z - it.oz};
            };
            const auto forAll = [&](auto&& fn) {
                size_t i = 0;
                for (uint32_t z = 0; z < it.sz; ++z) {
                    for (uint32_t y = 0; y < it.sy; ++y) {
                        for (uint32_t x = 0; x < it.sx; ++x) fn(x, y, z, i++);
                    }
                }
            };
            std::vector<float> fwd(a.size()), wantMac(a.size()), wantSl(a.size());
            forAll([&](uint32_t x, uint32_t y, uint32_t z, size_t i) {
                const Float3 g = origin(x, y, z, dt);
                fwd[i] = trilinearSample(a, it.sx, it.sy, it.sz, g.x, g.y, g.z);
                wantSl[i] = fwd[i] * decay;
            });
            forAll([&](uint32_t x, uint32_t y, uint32_t z, size_t i) {
                const Float3 b = origin(x, y, z, -dt);
                const float back = trilinearSample(fwd, it.sx, it.sy, it.sz, b.x, b.y, b.z);
                const Float3 g = origin(x, y, z, dt);
                const uint32_t lo[3] = {uint32_t(clampGridCoord(g.x, it.sx)), uint32_t(clampGridCoord(g.y, it.sy)),
                                        uint32_t(clampGridCoord(g.z, it.sz))};
                float mn = 1e30f, mx = -1e30f;
                for (uint32_t k = 0; k < 8; ++k) {
                    const uint32_t cx = std::min(lo[0] + (k & 1u), it.sx - 1u);
                    const uint32_t cy = std::min(lo[1] + ((k >> 1) & 1u), it.sy - 1u);
                    const uint32_t cz = std::min(lo[2] + (k >> 2), it.sz - 1u);
                    const float v = a[cx + it.sx * (cy + it.sy * size_t(cz))];
                    mn = std::min(mn, v);
                    mx = std::max(mx, v);
                }
                wantMac[i] = std::clamp(fwd[i] + 0.5f * (a[i] - back), mn, mx) * decay;
            });
            CHECK(mac.*(it.field) == wantMac);
            CHECK(sl.*(it.field) == wantSl);
        }
    }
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
