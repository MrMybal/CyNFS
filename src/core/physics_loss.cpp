// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "cynfs/core/physics_loss.hpp"

#include "cynnl/core/types.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace cynfs {

namespace {

template <typename T>
PhysicsLossTerms physicsLossT(const PoissonSystem& sys, std::span<const T> q, std::span<const T> qGT,
                              std::span<const T> dn, T K, const PhysicsLossParams& prm, std::span<T> grad) {
    const size_t n = q.size();
    std::vector<T> aq(n), r(n, T(0));
    applyPoisson(sys, q, std::span<T>(aq));
    double sumL2 = 0.0, sumDiv = 0.0;
    uint32_t nf = 0;
    for (size_t c = 0; c < n; ++c) {
        if (sys.stencils[c].diag == 0u) continue;
        ++nf;
        const T e = q[c] - qGT[c];
        r[c] = dn[c] + K * aq[c];
        sumL2 += double(e) * double(e);
        sumDiv += double(r[c]) * double(r[c]);
    }
    PhysicsLossTerms t{};
    if (nf == 0) {
        std::fill(grad.begin(), grad.end(), T(0));
        return t;
    }
    t.l2 = sumL2 / nf;
    t.divergence = sumDiv / nf;
    t.total = double(prm.l2Weight) * t.l2 + double(prm.divergenceWeight) * t.divergence;
    if (!grad.empty()) {
        std::vector<T> ar(n);
        applyPoisson(sys, std::span<const T>(r), std::span<T>(ar));
        const T cL2 = T(2) * T(prm.l2Weight) / T(nf);
        const T cDiv = T(2) * T(prm.divergenceWeight) * K / T(nf);
        for (size_t c = 0; c < n; ++c) {
            grad[c] = sys.stencils[c].diag == 0u ? T(0) : cL2 * (q[c] - qGT[c]) + cDiv * ar[c];
        }
    }
    return t;
}

} // namespace

PhysicsLossTerms physicsLoss(const PoissonSystem& sys, std::span<const float> q, std::span<const float> qGT,
                             std::span<const float> dn, float outputScale, const PhysicsLossParams& params,
                             std::span<float> grad) {
    return physicsLossT<float>(sys, q, qGT, dn, outputScale, params, grad);
}

PhysicsLossTerms physicsLoss(const PoissonSystem& sys, std::span<const double> q, std::span<const double> qGT,
                             std::span<const double> dn, double outputScale, const PhysicsLossParams& params,
                             std::span<double> grad) {
    return physicsLossT<double>(sys, q, qGT, dn, outputScale, params, grad);
}

GradCheckReport checkPhysicsLossGradient(const PoissonSystem& sys, std::span<const double> q,
                                         std::span<const double> qGT, std::span<const double> dn,
                                         double outputScale, const PhysicsLossParams& params, uint32_t probes,
                                         double eps, uint64_t seed) {
    const size_t n = q.size();
    std::vector<double> grad(n);
    (void)physicsLoss(sys, q, qGT, dn, outputScale, params, grad);
    std::vector<uint32_t> fluid;
    for (uint32_t c = 0; c < n; ++c) {
        if (sys.stencils[c].diag != 0u) fluid.push_back(c);
    }
    GradCheckReport rep{};
    if (fluid.empty()) return rep;
    cynnl::Rng rng(seed);
    std::vector<double> qp(q.begin(), q.end());
    for (uint32_t i = 0; i < probes; ++i) {
        const uint32_t c = fluid[rng.nextU32() % fluid.size()];
        const double orig = qp[c];
        qp[c] = orig + eps;
        const double lp = physicsLoss(sys, std::span<const double>(qp), qGT, dn, outputScale, params, {}).total;
        qp[c] = orig - eps;
        const double lm = physicsLoss(sys, std::span<const double>(qp), qGT, dn, outputScale, params, {}).total;
        qp[c] = orig;
        const double num = (lp - lm) / (2.0 * eps);
        const double ana = grad[c];
        const double absErr = std::fabs(num - ana);
        const double denom = std::max({std::fabs(num), std::fabs(ana), 1e-10});
        rep.maxAbsError = std::max(rep.maxAbsError, absErr);
        rep.maxRelError = std::max(rep.maxRelError, absErr / denom);
        ++rep.probes;
    }
    return rep;
}

} // namespace cynfs
