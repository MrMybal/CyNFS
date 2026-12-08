// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Combined physical loss of the neural pressure predictor.
//
// The network outputs q per cell; the pressure is p = q * s * K (s = max |d|, K = outputScale).
// With dn = d / s and qGT = p_GT / (s K), over the Nf fluid cells:
//
//   r      = dn + K * A q                     (divergence after projection, in units of s)
//   L_L2   = (1 / Nf) sum_i (q_i - qGT_i)^2
//   L_div  = (1 / Nf) sum_i r_i^2             (= ||div(u* - grad p)||^2 / (Nf s^2))
//   L      = wL2 * L_L2 + lambdaDiv * L_div
//
//   dL/dq_i = (2 wL2 / Nf) (q_i - qGT_i) + (2 lambdaDiv K / Nf) (A r)_i      (A is symmetric)
//
// The gradient is exact for the discrete operator and is checked against central finite
// differences in double precision (checkPhysicsLossGradient, cynfs-tests-cpu).

#pragma once

#include "cynfs/core/grid.hpp"

#include <span>

namespace cynfs {

struct PhysicsLossParams {
    float l2Weight = 1.0f;
    float divergenceWeight = 0.05f; // lambda_div
};

struct PhysicsLossTerms {
    double l2 = 0.0;
    double divergence = 0.0;
    double total = 0.0;
};

// grad may be empty (loss only); otherwise nx*ny*nz floats (0 in solid cells).
PhysicsLossTerms physicsLoss(const PoissonSystem& sys, std::span<const float> q, std::span<const float> qGT,
                             std::span<const float> dn, float outputScale, const PhysicsLossParams& params,
                             std::span<float> grad);
PhysicsLossTerms physicsLoss(const PoissonSystem& sys, std::span<const double> q, std::span<const double> qGT,
                             std::span<const double> dn, double outputScale, const PhysicsLossParams& params,
                             std::span<double> grad);

struct GradCheckReport {
    double maxAbsError = 0.0;
    double maxRelError = 0.0;  // |analytic - numeric| / max(|analytic|, |numeric|, floor)
    uint32_t probes = 0;
};

// Central differences on `probes` random fluid cells (step eps), double precision.
GradCheckReport checkPhysicsLossGradient(const PoissonSystem& sys, std::span<const double> q,
                                         std::span<const double> qGT, std::span<const double> dn,
                                         double outputScale, const PhysicsLossParams& params, uint32_t probes,
                                         double eps, uint64_t seed);

} // namespace cynfs
