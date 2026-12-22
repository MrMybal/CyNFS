// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Internal helpers shared by the CPU and GPU trainers.

#pragma once

#include "cynfs/train/trainer.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace cynfs::train::detail {

inline std::string fmt(double v) {
    char b[32];
    std::snprintf(b, sizeof(b), "%.5g", v);
    return b;
}

// Gives the scene of one step to a session; the error of the first refused value.
inline Status applyScene(CpuNfsSession& s, const SceneFrame& f) {
    if (auto st = s.setBoundary(f.boundary); !st.ok()) return st;
    if (auto st = s.setSources(f.sources); !st.ok()) return st;
    return s.setObstacles(f.obstacles);
}

// first = loss of step 0, last = mean of the last 10 % of the steps.
inline void finishReport(TrainReport& rep, const std::vector<PhysicsLossTerms>& terms) {
    if (terms.empty()) return;
    rep.first = terms.front();
    const size_t tail = std::max<size_t>(1, terms.size() / 10);
    PhysicsLossTerms acc{};
    for (size_t i = terms.size() - tail; i < terms.size(); ++i) {
        acc.l2 += terms[i].l2;
        acc.divergence += terms[i].divergence;
        acc.total += terms[i].total;
    }
    acc.l2 /= double(tail);
    acc.divergence /= double(tail);
    acc.total /= double(tail);
    rep.last = acc;
}

} // namespace cynfs::train::detail
