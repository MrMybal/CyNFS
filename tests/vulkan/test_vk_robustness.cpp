// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Values a host should not give to the GPU session, and the way back to a sound state.

#include "vk_helpers.hpp"

#include <limits>

using namespace cynfs;
using namespace cynfs_test;

namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

bool sameState(const FluidState& a, const FluidState& b) {
    return a.u == b.u && a.v == b.v && a.w == b.w && a.density == b.density && a.temperature == b.temperature;
}

} // namespace

TEST_CASE("vulkan B1: non-finite host values are refused, and the previous ones are kept") {
    CYNFS_REQUIRE_GPU();
    SceneParams sc{};
    sc.preset = ScenePreset::PlumeAroundObstacle;
    const GridDims d{16, 16, 16};
    auto gr = makeVkSceneSession(*host, sc, d, PressureSolver::Jacobi, 20);
    REQUIRE(gr.ok());
    vk::VkNfsSession& s = gr.value();
    REQUIRE(runVkScene(*host, s, sc, 5).ok());
    const auto refused = [](const Status& st) { return st.code == StatusCode::InvalidArgument; };
    SourceDesc src{};
    src.velX = kNaN;
    CHECK(refused(s.setSources(std::span<const SourceDesc>(&src, 1))));
    ObstacleDesc obs{};
    obs.velY = kNaN;
    CHECK(refused(s.setObstacles(std::span<const ObstacleDesc>(&obs, 1))));
    SimParams prm{};
    prm.dt = kNaN;
    CHECK(refused(s.setParams(prm)));
    DomainBoundary bnd{};
    bnd.inflowVelocity.x = kNaN;
    CHECK(refused(s.setBoundary(bnd)));
    CHECK(refused(s.setSources(std::vector<SourceDesc>(kMaxSources + 1u)))); // B4: used to be cut to 8
    CHECK(refused(s.setObstacles(std::vector<ObstacleDesc>(kMaxObstacles + 1u))));
    CHECK(vk::makeGpuScene(d, bnd, SimParams{}, 0u, std::vector<ObstacleDesc>(kMaxObstacles + 1u), {}, false)
              .status()
              .code == StatusCode::InvalidArgument);
    LatentControls ctl{};
    ctl.windX = kNaN;
    CHECK(refused(s.setLatentControls(ctl)));
    vk::VkNfsSessionCreateInfo ci{};
    ci.dims = d;
    ci.params = prm;
    CHECK(refused(vk::VkNfsSession::create(host->ctx(), ci).status()));

    FluidState st;
    REQUIRE(s.downloadState(host->queue(), host->commandPool(), st).ok());
    CHECK(isFinite(st));
    FluidState bad = st;
    bad.w[7] = kNaN;
    CHECK(refused(s.uploadState(host->queue(), host->commandPool(), bad)));
    REQUIRE(s.step(host->queue(), host->commandPool(), 5).ok());
    REQUIRE(s.downloadState(host->queue(), host->commandPool(), st).ok());
    CHECK(isFinite(st));
}

TEST_CASE("vulkan: a wind tunnel always starts with the inflow speed") {
    // The initial speed was filled twice (0, then the inflow) without a barrier in between: now and
    // then the 0 won, and the tunnel started without wind.
    CYNFS_REQUIRE_GPU();
    SceneParams sc{};
    sc.preset = ScenePreset::MovingObstacle;
    auto gr = makeVkSceneSession(*host, sc, {20, 16, 12}, PressureSolver::Jacobi, 20);
    REQUIRE(gr.ok());
    vk::VkNfsSession& s = gr.value();
    FluidState first, again;
    int different = 0;
    for (int run = 0; run < 60; ++run) {
        REQUIRE(runVkScene(*host, s, sc, 7).ok());
        REQUIRE(s.downloadState(host->queue(), host->commandPool(), run == 0 ? first : again).ok());
        if (run > 0 && !sameState(first, again)) ++different;
        s.reset();
    }
    CHECK(different == 0);
}

TEST_CASE("vulkan B5: the clock of a session is still right after hours") {
    CYNFS_REQUIRE_GPU();
    vk::VkNfsSessionCreateInfo ci{};
    ci.dims = {8, 8, 8};
    ci.params.dt = 1.0f / 60.0f;
    auto r = vk::VkNfsSession::create(host->ctx(), ci);
    REQUIRE(r.ok());
    for (uint32_t i = 0; i < 8u * 3600u * 60u; ++i) r.value().endStep();
    CHECK(std::fabs(r.value().time() - 28800.0) < 0.01);
}

TEST_CASE("vulkan B1: reset() restarts the simulation from the state of create()") {
    CYNFS_REQUIRE_GPU();
    const GridDims d{20, 16, 12};
    for (ScenePreset preset : {ScenePreset::PlumeAroundObstacle, ScenePreset::MovingObstacle}) {
        SceneParams sc{};
        sc.preset = preset;
        auto gr = makeVkSceneSession(*host, sc, d, PressureSolver::Jacobi, 20);
        REQUIRE(gr.ok());
        vk::VkNfsSession& s = gr.value();
        FluidState first, again;
        REQUIRE(runVkScene(*host, s, sc, 7).ok());
        REQUIRE(s.downloadState(host->queue(), host->commandPool(), first).ok());
        // Finite host values whose sums overflow on the device, where no check can stop them.
        const float big = std::numeric_limits<float>::max();
        SourceDesc jets[2];
        jets[0].centerX = 0.3f;
        jets[0].velX = jets[0].velY = big;
        jets[1].centerX = 0.7f;
        jets[1].velX = jets[1].velY = -big;
        REQUIRE(s.setSources(jets).ok());
        CHECK(s.step(host->queue(), host->commandPool(), 2).code == StatusCode::OutOfRange);
        REQUIRE(s.downloadState(host->queue(), host->commandPool(), again).ok());
        CHECK_FALSE(isFinite(again));
        s.reset();
        CHECK(s.time() == 0.0);
        CHECK(s.frame() == 0u);
        REQUIRE(runVkScene(*host, s, sc, 7).ok());
        REQUIRE(s.downloadState(host->queue(), host->commandPool(), again).ok());
        CHECK(isFinite(again));
        CHECK(sameState(first, again));
    }
}

TEST_CASE("vulkan A1: a step tells that a density is no longer finite") {
    CYNFS_REQUIRE_GPU();
    SceneParams sc{};
    auto gr = makeVkSceneSession(*host, sc, {16, 16, 16}, PressureSolver::Jacobi, 20);
    REQUIRE(gr.ok());
    vk::VkNfsSession& s = gr.value();
    CHECK(s.checkState(host->queue(), host->commandPool()).ok()); // before the first step
    FluidState st;
    st.resize({16, 16, 16});
    REQUIRE(s.uploadState(host->queue(), host->commandPool(), st).ok());
    CHECK(s.checkState(host->queue(), host->commandPool()).ok()); // no step yet either
    REQUIRE(s.step(host->queue(), host->commandPool(), 3).ok());
    // The density overflows but does not act on the speeds: the divergence alone cannot tell.
    SimParams growing = s.desc().params;
    growing.buoyancyDensity = 0.0f;
    growing.densityDissipation = -1.0f;
    REQUIRE(s.setParams(growing).ok());
    st.density.assign(st.density.size(), std::numeric_limits<float>::max());
    REQUIRE(s.uploadState(host->queue(), host->commandPool(), st).ok());
    CHECK(s.step(host->queue(), host->commandPool()).code == StatusCode::OutOfRange);
    StepStats stats;
    REQUIRE(s.readStats(host->queue(), host->commandPool(), stats).ok());
    CHECK(std::isfinite(stats.after.maxAbs));
    growing.densityDissipation = 0.0f;
    REQUIRE(s.setParams(growing).ok());
    s.reset();
    CHECK(s.step(host->queue(), host->commandPool(), 3).ok());
}
