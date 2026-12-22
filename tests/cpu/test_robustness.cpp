// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Values a host should not give (NaN, infinity...) and the way back to a sound state.

#include "test_helpers.hpp"

#include "cynfs/core/slices.hpp"

#include <doctest/doctest.h>

#include <functional>
#include <limits>

using namespace cynfs;
using namespace cynfs_test;

namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

SceneParams plume() {
    SceneParams sc{};
    sc.preset = ScenePreset::PlumeAroundObstacle;
    return sc;
}

bool sameState(const FluidState& a, const FluidState& b) {
    return a.u == b.u && a.v == b.v && a.w == b.w && a.density == b.density && a.temperature == b.temperature;
}

} // namespace

TEST_CASE("B1: a NaN source for one frame is refused and does not reach the fields") {
    // It used to give an undefined index in the trilinear sampling, then NaN in every cell.
    const SceneParams sc = plume();
    auto sr = makeSceneSession(sc, {16, 16, 16}, PressureSolver::Jacobi, 20);
    auto ref = makeSceneSession(sc, {16, 16, 16}, PressureSolver::Jacobi, 20);
    REQUIRE(sr.ok());
    REQUIRE(ref.ok());
    CpuNfsSession& s = sr.value();
    REQUIRE(runScene(s, sc, 5).ok());
    std::vector<SourceDesc> bad = evaluateScene(sc, s.state().dims, 0.0f).sources;
    bad[0].velX = kNaN;
    CHECK(s.setSources(bad).code == StatusCode::InvalidArgument);
    REQUIRE(s.step().ok()); // with the previous sources
    CHECK(isFinite(s.state()));
    REQUIRE(runScene(s, sc, 4).ok());
    // Same result as a session that never saw the bad value.
    REQUIRE(runScene(ref.value(), sc, 5).ok());
    REQUIRE(ref.value().step().ok());
    REQUIRE(runScene(ref.value(), sc, 4).ok());
    CHECK(sameState(s.state(), ref.value().state()));
}

TEST_CASE("B1: every host value of a session is checked, and the previous one is kept") {
    CpuSessionDesc d{};
    d.dims = {8, 8, 8};
    auto sr = CpuNfsSession::create(d);
    REQUIRE(sr.ok());
    CpuNfsSession& s = sr.value();
    const auto refused = [](const Status& st) { return st.code == StatusCode::InvalidArgument; };
    for (float bad : {kNaN, kInf, -kInf}) {
        for (float SourceDesc::* f : {&SourceDesc::centerX, &SourceDesc::centerY, &SourceDesc::centerZ, &SourceDesc::radius,
                                      &SourceDesc::density, &SourceDesc::temperature, &SourceDesc::velX, &SourceDesc::velY,
                                      &SourceDesc::velZ}) {
            SourceDesc v[2];
            v[1].*f = bad;
            CHECK(refused(s.setSources(v)));
            v[1].enabled = 0u; // a disabled source is not read
            CHECK(s.setSources(v).ok());
        }
        for (float ObstacleDesc::* f : {&ObstacleDesc::centerX, &ObstacleDesc::centerY, &ObstacleDesc::centerZ,
                                        &ObstacleDesc::sizeX, &ObstacleDesc::sizeY, &ObstacleDesc::sizeZ,
                                        &ObstacleDesc::velX, &ObstacleDesc::velY, &ObstacleDesc::velZ}) {
            ObstacleDesc v[2];
            v[1].*f = bad;
            CHECK(refused(s.setObstacles(v)));
        }
        for (float SimParams::* f : {&SimParams::dt, &SimParams::buoyancyDensity, &SimParams::buoyancyTemperature,
                                     &SimParams::ambientTemperature, &SimParams::vorticityEpsilon,
                                     &SimParams::densityDissipation, &SimParams::temperatureDissipation,
                                     &SimParams::velocityDissipation, &SimParams::jacobiOmega}) {
            SimParams v{};
            v.*f = bad;
            CHECK(refused(s.setParams(v)));
            CpuSessionDesc c = d;
            c.params = v;
            CHECK(refused(CpuNfsSession::create(c).status()));
        }
        for (float Float3::* f : {&Float3::x, &Float3::y, &Float3::z}) {
            DomainBoundary v{};
            v.inflowVelocity.*f = bad;
            CHECK(refused(s.setBoundary(v)));
            CpuSessionDesc c = d;
            c.boundary = v;
            CHECK(refused(CpuNfsSession::create(c).status()));
        }
        for (float LatentControls::* f : {&LatentControls::inflow, &LatentControls::windX, &LatentControls::windZ,
                                          &LatentControls::obstacleX, &LatentControls::obstacleY, &LatentControls::obstacleZ}) {
            LatentControls v{};
            v.*f = bad;
            CHECK(refused(s.setLatentControls(v)));
        }
    }
    SimParams pole{}; // 1 + dt * k = 0
    pole.dt = 0.5f;
    pole.velocityDissipation = -2.0f;
    CHECK(refused(s.setParams(pole)));
    CHECK(s.params().dt == SimParams{}.dt);
    CHECK(s.params().velocityDissipation == 0.0f);
    CHECK(s.boundary().inflowVelocity.x == 0.0f);
}

TEST_CASE("B1: sampling and slices take NaN and infinite values without an invalid index") {
    std::vector<float> a(4 * 5 * 6);
    for (size_t i = 0; i < a.size(); ++i) a[i] = float(i);
    CHECK(trilinearSample(a, 4, 5, 6, kNaN, kNaN, kNaN) == a.front());
    CHECK(trilinearSample(a, 4, 5, 6, kInf, kInf, kInf) == a.back());
    CHECK(trilinearSample(a, 4, 5, 6, -kInf, -1.0f, 0.0f) == a.front());
    const std::vector<float> bad(64, kNaN);
    CHECK_FALSE(magnitudeSlice({4, 4, 4}, bad, 0, 1.0f, {}).empty()); // used to crash
    CHECK_FALSE(divergingSlice({4, 4, 4}, bad, 0, 1.0f, {}).empty());
    CHECK_FALSE(densitySlice({4, 4, 4}, bad, 0, {}).empty());
}

TEST_CASE("A1: a step tells that the state is no longer finite, and reset() repairs the session") {
    const SceneParams sc = plume();
    const GridDims d{12, 14, 10};
    const auto lost = [](const Status& st) { return st.code == StatusCode::OutOfRange; };
    for (PressureSolver solver : {PressureSolver::Jacobi, PressureSolver::RedBlackGaussSeidel, PressureSolver::Pcg}) {
        auto sr = makeSceneSession(sc, d, solver, 20);
        REQUIRE(sr.ok());
        CpuNfsSession& s = sr.value();
        CHECK(s.checkState().ok());
        REQUIRE(runScene(s, sc, 3).ok());
        // Finite host values whose sums overflow.
        const float big = std::numeric_limits<float>::max();
        SourceDesc jets[2];
        jets[0].centerX = 3.0f;
        jets[1].centerX = 9.0f;
        for (SourceDesc& j : jets) {
            j.centerY = 7.0f;
            j.centerZ = 5.0f;
        }
        jets[0].velX = jets[0].velY = big;
        jets[1].velX = jets[1].velY = -big;
        REQUIRE(s.setSources(jets).ok());
        CHECK(lost(s.step()));
        CHECK(lost(s.checkState()));
        CHECK_FALSE(std::isfinite(s.lastStats().before.maxAbs));
        CHECK(s.frame() == 4u); // the step is counted
        s.reset();
        CHECK(s.checkState().ok());
        CHECK(runScene(s, sc, 3).ok());
        // A quantity that does not act on the speeds.
        SimParams growing = s.params();
        growing.buoyancyDensity = 0.0f;
        growing.densityDissipation = -1.0f;
        REQUIRE(s.setParams(growing).ok());
        for (float& v : s.mutableState().density) v = big;
        CHECK(lost(s.step()));
        CHECK(isFinite(s.state().u));
    }
}

TEST_CASE("A1: the statistics do not hide a cell that is not finite") {
    ObstacleField obs;
    buildObstacleField({4, 4, 4}, {}, {}, obs);
    PoissonSystem sys;
    buildPoissonSystem({4, 4, 4}, obs, 63u, sys);
    std::vector<float> div(64, 0.5f);
    const std::vector<float> p(64, 0.0f);
    CHECK(divergenceStats(div, obs).maxAbs == 0.5);
    CHECK(divergenceScale(div, obs) == 0.5f);
    for (float bad : {kNaN, kInf, -kInf}) {
        div[20] = bad;
        CHECK_FALSE(std::isfinite(divergenceStats(div, obs).maxAbs));
        CHECK_FALSE(std::isfinite(divergenceStats(div, obs).rms));
        CHECK_FALSE(std::isfinite(divergenceScale(div, obs)));
        CHECK_FALSE(std::isfinite(poissonRelativeResidual(sys, div, p)));
    }
}

TEST_CASE("B4: what a session cannot use is refused, not dropped") {
    const SceneParams sc = plume();
    const GridDims d{8, 8, 8};
    auto sr = makeSceneSession(sc, d, PressureSolver::Jacobi, 20);
    REQUIRE(sr.ok());
    CpuNfsSession& s = sr.value();
    const auto refused = [](const Status& st) { return st.code == StatusCode::InvalidArgument; };
    const auto solidCells = [&] {
        size_t n = 0;
        for (uint32_t id : s.obstacles().solidId) n += id != 0u;
        return n;
    };
    // Mask: one value per cell. A small one used to be ignored, and the GPU session refused it.
    std::vector<uint8_t> mask(d.cellCount(), 0u);
    mask[0] = mask[100] = 1u;
    REQUIRE(s.setUserObstacleMask(mask).ok());
    CHECK(refused(s.setUserObstacleMask(std::vector<uint8_t>(100, 1u))));
    REQUIRE(s.step().ok());
    CHECK(solidCells() == 2u); // the previous mask
    REQUIRE(s.setUserObstacleMask({}).ok());
    REQUIRE(s.step().ok());
    CHECK(solidCells() == 0u);
    // Sources and obstacles: the ninth one used to disappear.
    std::vector<SourceDesc> sources(kMaxSources + 1u);
    CHECK(refused(s.setSources(sources)));
    sources.pop_back();
    CHECK(s.setSources(sources).ok());
    std::vector<ObstacleDesc> obstacles(kMaxObstacles + 1u);
    CHECK(refused(s.setObstacles(obstacles)));
    obstacles.pop_back();
    CHECK(s.setObstacles(obstacles).ok());
    obstacles[3].shape = 3u;
    CHECK(refused(s.setObstacles(obstacles)));
    CHECK(refused(s.setLatent(std::vector<float>(4)))); // not a latent session

    // The functions below the session.
    ObstacleField obs;
    CHECK(refused(buildObstacleField(d, std::vector<ObstacleDesc>(kMaxObstacles + 1u), {}, obs)));
    CHECK(refused(buildObstacleField(d, {}, std::vector<uint8_t>(5, 1u), obs)));
    CHECK(obs.solidId == std::vector<uint32_t>(d.cellCount(), 0u));
    FluidState state;
    state.resize(d);
    std::vector<float> vort;
    CHECK(refused(applySourcesAndForces(state, obs, std::vector<SourceDesc>(kMaxSources + 1u), SimParams{}, vort)));
    CHECK(maxAbs(state.density) == 0.0f);
}

TEST_CASE("B5: the clock of a session is still right after hours") {
    // Summed in float, 8 hours at 60 Hz read as 8 h 10 min.
    CpuSessionDesc d{};
    d.dims = {4, 4, 4};
    d.params.dt = 1.0f / 60.0f;
    auto sr = CpuNfsSession::create(d);
    REQUIRE(sr.ok());
    CpuNfsSession& s = sr.value();
    const uint32_t steps = 8u * 3600u * 60u;
    for (uint32_t i = 0; i < steps; ++i) s.endStep();
    CHECK(std::fabs(s.time() - 28800.0) < 0.01);
    CHECK(s.frame() == steps);
    // The scenes follow it: at that hour, a float moves by 2 ms steps.
    SceneParams sc = plume();
    sc.obstaclePeriod = 1.0f;
    const auto center = [&](double t) { return evaluateScene(sc, {64, 64, 64}, t).obstacles[0].centerX; };
    CHECK(center(28800.0) != center(28800.001));
}

TEST_CASE("B1: reset() gives back the state of create(), whatever the fields hold") {
    for (ScenePreset preset : {ScenePreset::PlumeAroundObstacle, ScenePreset::MovingObstacle}) {
        SceneParams sc{};
        sc.preset = preset;
        auto sr = makeSceneSession(sc, {16, 20, 12}, PressureSolver::Pcg);
        REQUIRE(sr.ok());
        CpuNfsSession& s = sr.value();
        const FluidState initial = s.state();
        REQUIRE(runScene(s, sc, 6).ok());
        const FluidState first = s.state();
        for (float& v : s.mutableState().u) v = kNaN;
        s.mutableState().density[0] = kInf;
        (void)s.step();
        s.reset();
        CHECK(sameState(s.state(), initial));
        CHECK(s.time() == 0.0);
        CHECK(s.frame() == 0u);
        CHECK(s.lastStats().solverIterations == 0u);
        CHECK(maxAbs(std::vector<float>(s.pressure().begin(), s.pressure().end())) == 0.0f);
        REQUIRE(runScene(s, sc, 6).ok());
        CHECK(sameState(s.state(), first)); // the same simulation again, bit for bit
    }
}
