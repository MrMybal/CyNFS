// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Pressure Poisson solvers of the CPU reference: A p = -d with A from PoissonSystem (grid.hpp).
//   - Jacobi (damped, weight omega)           : the classic GPU baseline, `iterations` sweeps.
//   - Red-Black Gauss-Seidel (SOR, weight w)  : in place, two colours per sweep.
//   - PCG (Jacobi preconditioner, double)     : the exact ground truth p_GT (relative residual tol).
// Every function leaves solid cells at p = 0.

#pragma once

#include "cynfs/core/grid.hpp"

#include <span>

namespace cynfs {

struct PressureSolveResult {
    uint32_t iterations = 0;
    double relativeResidual = 0.0; // ||A p + d|| / ||d|| (L2 over fluid cells)
    bool diverged = false;         // PCG only: the solver ended further from the solution than p = 0
};

// One damped-Jacobi sweep: pOut_i = (1 - omega) pIn_i + omega (-d_i + sum_fluid pIn_j) / diag_i.
void jacobiSweep(const PoissonSystem& sys, std::span<const float> div, std::span<const float> pIn,
                 std::span<float> pOut, float omega);

// `iterations` sweeps starting from the content of p (zero it for a cold start). `scratch` holds
// nx*ny*nz floats. Returns the relative residual after the last sweep.
PressureSolveResult solveJacobi(const PoissonSystem& sys, std::span<const float> div, std::span<float> p,
                                std::span<float> scratch, uint32_t iterations, float omega);

PressureSolveResult solveRedBlackGaussSeidel(const PoissonSystem& sys, std::span<const float> div,
                                             std::span<float> p, uint32_t iterations, float omega = 1.0f);

struct PcgOptions {
    double relativeTolerance = 1e-7;
    uint32_t maxIterations = 4000;
};
// Starts from p = 0. An air pocket without any open face (a closed room, or the whole domain) has a
// solution only if the mean of its divergence is zero: that mean is removed first, pocket by pocket,
// and the pressure of each pocket is returned with zero mean. relativeResidual then measures what is
// left of the solvable part; after the projection, every cell of the pocket keeps the mean.
// p is the best solution met, never worse than p = 0; `diverged` tells that the solver went astray
// (non-finite divergence, system that is not a PoissonSystem).
PressureSolveResult solvePcg(const PoissonSystem& sys, std::span<const float> div, std::span<float> p,
                             const PcgOptions& options = {});

[[nodiscard]] double poissonRelativeResidual(const PoissonSystem& sys, std::span<const float> div,
                                             std::span<const float> p);

} // namespace cynfs
