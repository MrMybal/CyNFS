// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "cynfs/core/pressure.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace cynfs {

namespace {

template <typename T>
inline T neighborSum(const PoissonSystem& sys, std::span<const T> p, uint32_t c, CellStencil s) noexcept {
    const GridDims& d = sys.dims;
    T sum = T(0);
    if (s.fluidNeighbors & 1u) sum += p[c - 1u];
    if (s.fluidNeighbors & 2u) sum += p[c + 1u];
    if (s.fluidNeighbors & 4u) sum += p[c - d.nx];
    if (s.fluidNeighbors & 8u) sum += p[c + d.nx];
    if (s.fluidNeighbors & 16u) sum += p[c - d.nx * d.ny];
    if (s.fluidNeighbors & 32u) sum += p[c + d.nx * d.ny];
    return sum;
}

double dot(std::span<const double> a, std::span<const double> b) {
    return cynnl::parallelReduce<double>(
        static_cast<uint32_t>(a.size()), 0.0,
        [&](uint32_t s, uint32_t e) {
            double acc = 0.0;
            for (uint32_t i = s; i < e; ++i) acc += a[i] * b[i];
            return acc;
        },
        [](double x, double y) { return x + y; }, 4096u);
}

} // namespace

void jacobiSweep(const PoissonSystem& sys, std::span<const float> div, std::span<const float> pIn,
                 std::span<float> pOut, float omega) {
    const GridDims& d = sys.dims;
    const uint32_t slice = d.nx * d.ny;
    cynnl::parallelFor(d.nz, [&](uint32_t zb, uint32_t ze, uint32_t) {
        for (uint32_t c = zb * slice; c < ze * slice; ++c) {
            const CellStencil s = sys.stencils[c];
            if (s.diag == 0u) {
                pOut[c] = 0.0f;
                continue;
            }
            const float sum = neighborSum<float>(sys, pIn, c, s);
            const float jac = (sum - div[c]) / float(s.diag);
            pOut[c] = (1.0f - omega) * pIn[c] + omega * jac;
        }
    }, 1u);
}

double poissonRelativeResidual(const PoissonSystem& sys, std::span<const float> div, std::span<const float> p) {
    const size_t n = div.size();
    std::vector<float> ap(n);
    applyPoisson(sys, p, ap);
    double r2 = 0.0, b2 = 0.0;
    for (size_t c = 0; c < n; ++c) {
        if (sys.stencils[c].diag == 0u) continue;
        const double r = double(ap[c]) + double(div[c]);
        r2 += r * r;
        b2 += double(div[c]) * double(div[c]);
    }
    return b2 > 0.0 ? std::sqrt(r2 / b2) : 0.0;
}

PressureSolveResult solveJacobi(const PoissonSystem& sys, std::span<const float> div, std::span<float> p,
                                std::span<float> scratch, uint32_t iterations, float omega) {
    std::span<float> a = p;
    std::span<float> b = scratch;
    for (uint32_t i = 0; i < iterations; ++i) {
        jacobiSweep(sys, div, a, b, omega);
        std::swap(a, b);
    }
    if (a.data() != p.data()) std::copy(a.begin(), a.end(), p.begin());
    return {iterations, poissonRelativeResidual(sys, div, p)};
}

PressureSolveResult solveRedBlackGaussSeidel(const PoissonSystem& sys, std::span<const float> div, std::span<float> p,
                                             uint32_t iterations, float omega) {
    const GridDims& d = sys.dims;
    for (uint32_t it = 0; it < iterations; ++it) {
        for (uint32_t color = 0; color < 2u; ++color) {
            cynnl::parallelFor(d.nz, [&](uint32_t zb, uint32_t ze, uint32_t) {
                for (uint32_t z = zb; z < ze; ++z) {
                    for (uint32_t y = 0; y < d.ny; ++y) {
                        for (uint32_t x = (y + z + color) & 1u; x < d.nx; x += 2u) {
                            const uint32_t c = d.cell(x, y, z);
                            const CellStencil s = sys.stencils[c];
                            if (s.diag == 0u) {
                                p[c] = 0.0f;
                                continue;
                            }
                            const float sum = neighborSum<float>(sys, std::span<const float>(p), c, s);
                            const float gs = (sum - div[c]) / float(s.diag);
                            p[c] = (1.0f - omega) * p[c] + omega * gs;
                        }
                    }
                }
            }, 1u);
        }
    }
    return {iterations, poissonRelativeResidual(sys, div, p)};
}

PressureSolveResult solvePcg(const PoissonSystem& sys, std::span<const float> div, std::span<float> p,
                             const PcgOptions& opt) {
    const size_t n = div.size();
    std::vector<double> x(n, 0.0), r(n, 0.0), z(n, 0.0), s(n, 0.0), q(n, 0.0);
    std::vector<double> invDiag(n, 0.0);
    double meanB = 0.0;
    uint32_t active = 0;
    for (size_t c = 0; c < n; ++c) {
        const uint32_t dg = sys.stencils[c].diag;
        if (dg == 0u) continue;
        invDiag[c] = 1.0 / double(dg);
        r[c] = -double(div[c]);
        meanB += r[c];
        ++active;
    }
    if (!sys.hasDirichlet && active > 0) {
        meanB /= double(active);
        for (size_t c = 0; c < n; ++c) {
            if (invDiag[c] != 0.0) r[c] -= meanB;
        }
    }
    const double bNorm = std::sqrt(dot(r, r));
    PressureSolveResult res{};
    if (bNorm == 0.0) {
        std::fill(p.begin(), p.end(), 0.0f);
        return res;
    }
    for (size_t c = 0; c < n; ++c) z[c] = r[c] * invDiag[c];
    s = z;
    double rho = dot(r, z);
    const auto un = static_cast<uint32_t>(n);
    for (uint32_t it = 1; it <= opt.maxIterations; ++it) {
        applyPoisson(sys, std::span<const double>(s), std::span<double>(q));
        const double sq = dot(s, q);
        if (!(sq > 0.0)) break;
        const double alpha = rho / sq;
        cynnl::parallelFor(un, [&](uint32_t b, uint32_t e, uint32_t) {
            for (uint32_t c = b; c < e; ++c) {
                x[c] += alpha * s[c];
                r[c] -= alpha * q[c];
            }
        }, 4096u);
        const double rn = std::sqrt(dot(r, r));
        res.iterations = it;
        res.relativeResidual = rn / bNorm;
        if (res.relativeResidual < opt.relativeTolerance) break;
        cynnl::parallelFor(un, [&](uint32_t b, uint32_t e, uint32_t) {
            for (uint32_t c = b; c < e; ++c) z[c] = r[c] * invDiag[c];
        }, 4096u);
        const double rhoNew = dot(r, z);
        const double beta = rhoNew / rho;
        rho = rhoNew;
        cynnl::parallelFor(un, [&](uint32_t b, uint32_t e, uint32_t) {
            for (uint32_t c = b; c < e; ++c) s[c] = z[c] + beta * s[c];
        }, 4096u);
    }
    if (!sys.hasDirichlet && active > 0) {
        double mean = 0.0;
        for (size_t c = 0; c < n; ++c) {
            if (invDiag[c] != 0.0) mean += x[c];
        }
        mean /= double(active);
        for (size_t c = 0; c < n; ++c) {
            if (invDiag[c] != 0.0) x[c] -= mean;
        }
    }
    for (size_t c = 0; c < n; ++c) p[c] = invDiag[c] != 0.0 ? float(x[c]) : 0.0f;
    return res;
}

} // namespace cynfs
