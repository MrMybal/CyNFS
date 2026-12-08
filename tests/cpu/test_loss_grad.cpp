// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "cynfs/core/physics_loss.hpp"
#include "cynfs/core/pressure.hpp"

#include <doctest/doctest.h>

#include <cmath>
#include <vector>

using namespace cynfs;

namespace {

struct Problem {
    GridDims dims{12, 10, 9};
    DomainBoundary boundary{};
    ObstacleField obstacles;
    PoissonSystem sys;
};

Problem makeProblem() {
    Problem pb;
    pb.boundary.faces = {BoundaryType::Inflow, BoundaryType::Open, BoundaryType::Wall, BoundaryType::Open,
                         BoundaryType::Wall, BoundaryType::Wall};
    ObstacleDesc o{};
    o.shape = static_cast<uint32_t>(ObstacleShape::Box);
    o.centerX = 6.0f;
    o.centerY = 5.0f;
    o.centerZ = 4.5f;
    o.sizeX = 1.6f;
    o.sizeY = 2.1f;
    o.sizeZ = 1.2f;
    buildObstacleField(pb.dims, std::span<const ObstacleDesc>(&o, 1), {}, pb.obstacles);
    buildPoissonSystem(pb.dims, pb.obstacles, pb.boundary.openMask(), pb.sys);
    return pb;
}

} // namespace

TEST_CASE("loss: finite-difference check of the combined pressure + divergence loss (double)") {
    const Problem pb = makeProblem();
    const size_t n = pb.dims.cellCount();
    cynnl::Rng rng(2024);
    std::vector<double> q(n), qGT(n), dn(n);
    for (size_t c = 0; c < n; ++c) {
        q[c] = rng.nextUniform(-1.0f, 1.0f);
        qGT[c] = rng.nextUniform(-1.0f, 1.0f);
        dn[c] = pb.obstacles.solidId[c] ? 0.0 : rng.nextUniform(-1.0f, 1.0f);
    }
    for (float lambda : {0.0f, 0.05f, 1.0f}) {
        for (double K : {1.0, 3.7}) {
            PhysicsLossParams prm{};
            prm.l2Weight = 1.0f;
            prm.divergenceWeight = lambda;
            const GradCheckReport rep = checkPhysicsLossGradient(pb.sys, q, qGT, dn, K, prm, 64, 1e-5, 99);
            INFO("lambda " << lambda << " K " << K << " max rel err " << rep.maxRelError);
            CHECK(rep.probes == 64u);
            CHECK(rep.maxRelError < 1e-6);
        }
    }
    // Pure divergence term (no supervision): still exact.
    PhysicsLossParams divOnly{};
    divOnly.l2Weight = 0.0f;
    divOnly.divergenceWeight = 1.0f;
    CHECK(checkPhysicsLossGradient(pb.sys, q, qGT, dn, 2.0, divOnly, 64, 1e-5, 7).maxRelError < 1e-6);
}

TEST_CASE("loss: float and double versions agree; the exact pressure zeroes the divergence term") {
    const Problem pb = makeProblem();
    const size_t n = pb.dims.cellCount();
    cynnl::Rng rng(31);
    std::vector<float> d(n), p(n, 0.0f);
    for (size_t c = 0; c < n; ++c) d[c] = pb.obstacles.solidId[c] ? 0.0f : rng.nextUniform(-0.5f, 0.5f);
    REQUIRE(solvePcg(pb.sys, d, p, PcgOptions{1e-10, 5000}).relativeResidual < 1e-8);
    float s = 0.0f;
    for (size_t c = 0; c < n; ++c) s = std::max(s, std::fabs(d[c]));
    const float K = 2.5f;
    std::vector<float> dn(n), qGT(n), q(n), grad(n);
    std::vector<double> dnD(n), qGTD(n), qD(n), gradD(n);
    for (size_t c = 0; c < n; ++c) {
        dn[c] = d[c] / s;
        qGT[c] = p[c] / (s * K);
        q[c] = qGT[c] + 0.1f * rng.nextUniform(-1.0f, 1.0f);
        dnD[c] = dn[c];
        qGTD[c] = qGT[c];
        qD[c] = q[c];
    }
    PhysicsLossParams prm{};
    prm.divergenceWeight = 0.3f;
    const PhysicsLossTerms tf = physicsLoss(pb.sys, q, qGT, dn, K, prm, grad);
    const PhysicsLossTerms td = physicsLoss(pb.sys, qD, qGTD, dnD, double(K), prm, gradD);
    CHECK(tf.total == doctest::Approx(td.total).epsilon(1e-4));
    double maxDiff = 0.0, maxG = 0.0;
    for (size_t c = 0; c < n; ++c) {
        maxDiff = std::max(maxDiff, std::fabs(double(grad[c]) - gradD[c]));
        maxG = std::max(maxG, std::fabs(gradD[c]));
    }
    CHECK(maxDiff < 1e-4 * maxG);
    const PhysicsLossTerms exact = physicsLoss(pb.sys, qGT, qGT, dn, K, prm, {});
    CHECK(exact.l2 == 0.0);
    CHECK(exact.divergence < 1e-10);
}
