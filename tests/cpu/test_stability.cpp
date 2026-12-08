// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "test_helpers.hpp"

#include <doctest/doctest.h>

using namespace cynfs;
using namespace cynfs_test;

TEST_CASE("stability: 200 steps of every scene without NaN or blow-up (PCG and Jacobi-4)") {
    for (ScenePreset preset : {ScenePreset::RisingPlume, ScenePreset::MovingObstacle, ScenePreset::PlumeAroundObstacle}) {
        for (PressureSolver solver : {PressureSolver::Pcg, PressureSolver::Jacobi}) {
            SceneParams sc{};
            sc.preset = preset;
            sc.windX = 0.1f;
            auto sr = makeSceneSession(sc, {20, 24, 16}, solver, 4);
            REQUIRE(sr.ok());
            CpuNfsSession& s = sr.value();
            REQUIRE(runScene(s, sc, 200).ok());
            const FluidState& st = s.state();
            INFO(scenePresetName(preset) << " / " << pressureSolverName(solver));
            CHECK(allFinite(st.u));
            CHECK(allFinite(st.v));
            CHECK(allFinite(st.w));
            CHECK(allFinite(st.density));
            CHECK(maxAbs(st.u) < 50.0f);
            CHECK(maxAbs(st.v) < 50.0f);
            CHECK(maxAbs(st.w) < 50.0f);
            CHECK(maxAbs(st.density) <= 1.0001f); // MacCormack limiter: no new extrema
            if (solver == PressureSolver::Pcg) CHECK(s.lastStats().after.maxAbs < 1e-4);
        }
    }
}
