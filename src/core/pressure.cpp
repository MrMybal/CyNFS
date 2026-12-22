// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "cynfs/core/pressure.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <bit>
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

// Sums of fixed blocks, added in order: the same bits with any number of threads.
double dot(std::span<const double> a, std::span<const double> b) {
    constexpr size_t kBlock = 4096;
    const size_t n = a.size();
    std::vector<double> partial((n + kBlock - 1u) / kBlock, 0.0);
    cynnl::parallelFor(static_cast<uint32_t>(partial.size()), [&](uint32_t kb, uint32_t ke, uint32_t) {
        for (size_t k = kb; k < ke; ++k) {
            double acc = 0.0;
            for (size_t i = k * kBlock, e = std::min(n, i + kBlock); i < e; ++i) acc += a[i] * b[i];
            partial[k] = acc;
        }
    }, 1u);
    double sum = 0.0;
    for (double v : partial) sum += v;
    return sum;
}

// Air pockets that no open face reaches: their pressure is known up to a constant only.
struct SealedPockets {
    std::vector<uint32_t> pocketOf; // per cell: 0 = solid or connected to an open face, else 1 + index
    std::vector<uint32_t> cells;    // per pocket

    explicit SealedPockets(const PoissonSystem& sys) : pocketOf(sys.stencils.size(), 0u) {
        const uint32_t n = static_cast<uint32_t>(sys.stencils.size());
        const uint32_t stride[6] = {1u, 1u, sys.dims.nx, sys.dims.nx, sys.dims.nx * sys.dims.ny,
                                    sys.dims.nx * sys.dims.ny};
        std::vector<uint8_t> seen(n, 0u);
        std::vector<uint32_t> queue;
        for (uint32_t first = 0; first < n; ++first) {
            if (seen[first] != 0u || sys.stencils[first].diag == 0u) continue;
            bool open = false;
            queue.assign(1, first);
            seen[first] = 1u;
            for (size_t i = 0; i < queue.size(); ++i) {
                const uint32_t c = queue[i];
                const CellStencil s = sys.stencils[c];
                if (s.diag > uint32_t(std::popcount(s.fluidNeighbors))) open = true;
                for (uint32_t k = 0; k < 6u; ++k) {
                    if ((s.fluidNeighbors & (1u << k)) == 0u) continue;
                    const uint32_t nb = (k & 1u) != 0u ? c + stride[k] : c - stride[k];
                    if (seen[nb] != 0u) continue;
                    seen[nb] = 1u;
                    queue.push_back(nb);
                }
            }
            if (open) continue;
            cells.push_back(static_cast<uint32_t>(queue.size()));
            for (uint32_t c : queue) pocketOf[c] = static_cast<uint32_t>(cells.size());
        }
    }

    // Subtracts from v its mean over each pocket.
    void removeMeans(std::span<double> v) const {
        if (cells.empty()) return;
        std::vector<double> mean(cells.size() + 1u, 0.0);
        for (size_t c = 0; c < v.size(); ++c) mean[pocketOf[c]] += v[c];
        mean[0] = 0.0;
        for (size_t k = 0; k < cells.size(); ++k) mean[k + 1u] /= double(cells[k]);
        for (size_t c = 0; c < v.size(); ++c) {
            if (pocketOf[c] != 0u) v[c] -= mean[pocketOf[c]];
        }
    }
};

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
    return b2 != 0.0 ? std::sqrt(r2 / b2) : 0.0; // NaN when a value is not finite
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
    for (size_t c = 0; c < n; ++c) {
        const uint32_t dg = sys.stencils[c].diag;
        if (dg == 0u) continue;
        invDiag[c] = 1.0 / double(dg);
        r[c] = -double(div[c]);
    }
    const double dNorm = std::sqrt(dot(r, r));
    const SealedPockets pockets(sys);
    pockets.removeMeans(r);
    const double bNorm = std::sqrt(dot(r, r));
    PressureSolveResult res{};
    if (!std::isfinite(bNorm) || bNorm <= 1e-14 * dNorm) {
        // Not a number, or nothing solvable: rounding errors only once the means are removed.
        std::fill(p.begin(), p.end(), 0.0f);
        res.diverged = !std::isfinite(bNorm);
        res.relativeResidual = res.diverged ? 1.0 : 0.0;
        return res;
    }
    for (size_t c = 0; c < n; ++c) z[c] = r[c] * invDiag[c];
    s = z;
    double rho = dot(r, z);
    const auto un = static_cast<uint32_t>(n);
    // Best solution met. x = 0 comes first; x is copied only when the residual rises after a best.
    std::vector<double> bestX;
    double best = 1.0;
    double last = 1.0;
    bool xIsBest = true;
    for (uint32_t it = 1; it <= opt.maxIterations; ++it) {
        applyPoisson(sys, std::span<const double>(s), std::span<double>(q));
        const double sq = dot(s, q);
        if (!(sq > 0.0)) {
            res.diverged = sq != 0.0 && best >= 1.0; // 0: nothing left to solve
            break;
        }
        const double alpha = rho / sq;
        cynnl::parallelFor(un, [&](uint32_t b, uint32_t e, uint32_t) {
            for (uint32_t c = b; c < e; ++c) r[c] -= alpha * q[c];
        }, 4096u);
        last = std::sqrt(dot(r, r)) / bNorm;
        res.iterations = it;
        const bool better = last < best;
        if (!better && xIsBest) bestX = x;
        xIsBest = better;
        if (better) best = last;
        cynnl::parallelFor(un, [&](uint32_t b, uint32_t e, uint32_t) {
            for (uint32_t c = b; c < e; ++c) x[c] += alpha * s[c];
        }, 4096u);
        if (last < opt.relativeTolerance || !std::isfinite(last)) break;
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
    if (!xIsBest) x.swap(bestX);
    res.relativeResidual = best;
    res.diverged = res.diverged || !(last <= 1.0);
    pockets.removeMeans(x);
    for (size_t c = 0; c < n; ++c) p[c] = invDiag[c] != 0.0 ? float(x[c]) : 0.0f;
    return res;
}

} // namespace cynfs
