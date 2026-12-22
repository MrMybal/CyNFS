// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynfs/core/cpu_session.hpp"
#include "cynfs/core/scene.hpp"

#include <cmath>
#include <vector>

namespace cynfs_test {

using namespace cynfs;

// Gives one frame of a scene to a CPU or GPU session.
template <typename Session>
Status applyScene(Session& s, const SceneFrame& f) {
    if (auto st = s.setBoundary(f.boundary); !st.ok()) return st;
    if (auto st = s.setSources(f.sources); !st.ok()) return st;
    return s.setObstacles(f.obstacles);
}

// Runs `steps` steps of a scene on a CPU session (scene re-evaluated every step).
inline Status runScene(CpuNfsSession& s, const SceneParams& scene, uint32_t steps) {
    for (uint32_t i = 0; i < steps; ++i) {
        const SceneFrame f = evaluateScene(scene, s.state().dims, s.time());
        if (auto st = applyScene(s, f); !st.ok()) return st;
        if (auto st = s.step(); !st.ok()) return st;
    }
    return Status::success();
}

inline Result<CpuNfsSession> makeSceneSession(const SceneParams& scene, const GridDims& dims, PressureSolver solver,
                                              uint32_t iterations = 60, const NfsModel* model = nullptr,
                                              uint32_t polish = 4) {
    CpuSessionDesc d{};
    d.dims = dims;
    d.boundary = evaluateScene(scene, dims, 0.0f).boundary;
    d.params = defaultSimParams(scene.preset);
    d.solver = solver;
    d.iterations = iterations;
    d.polishIterations = polish;
    return CpuNfsSession::create(d, model);
}

inline bool allFinite(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

inline float maxAbs(const std::vector<float>& v) {
    float m = 0.0f;
    for (float x : v) m = std::fmax(m, std::fabs(x));
    return m;
}

} // namespace cynfs_test
