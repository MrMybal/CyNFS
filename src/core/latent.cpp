// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "cynfs/core/latent.hpp"

#include "cynnl/core/network.hpp"
#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>

namespace cynfs {

Status validateLatentControls(const LatentControls& controls) {
    if (!isFinite(controls.values())) {
        return Status::error(StatusCode::InvalidArgument, "the latent controls have a non-finite value");
    }
    return Status::success();
}

Status validateLatent(const LatentModelInfo& info, const LatentBasis& b) {
    const auto bad = [](const char* what) {
        return Status::error(StatusCode::InvalidArgument, std::string("latent model: ") + what);
    };
    if (auto st = validateDims(info.latentDims); !st.ok()) return st;
    const size_t K = b.latentDim;
    if (K == 0u || K > kMaxLatentDim || b.stateSize != info.latentDims.cellCount() * kLatentChannels ||
        b.mean.size() != b.stateSize || b.basis.size() != K * b.stateSize) {
        return bad("inconsistent sizes");
    }
    for (const auto* v : {&b.eigenvalues, &b.zMin, &b.zMax, &b.zStd, &b.dStd}) {
        if (v->size() != K) return bad("inconsistent sizes of the statistics");
        if (!isFinite(*v)) return bad("a statistic is not finite");
    }
    if (!isFinite(b.mean) || !isFinite(b.basis)) return bad("a value of the basis is not finite");
    const auto positive = [](float v) { return std::isfinite(v) && v > 0.0f; };
    if (!positive(info.densityScale) || !positive(info.velocityScale)) return bad("a scale is not finite and positive");
    if (!std::isfinite(info.clampMargin) || info.clampMargin < 0.0f) return bad("bad clamp margin");
    if (!std::isfinite(info.transitionDt) || info.transitionDt < 0.0f) return bad("bad transition time");
    for (size_t k = 0; k < K; ++k) {
        if (!positive(b.zStd[k])) return bad("zStd is not positive");
        const float margin = info.clampMargin * (b.zMax[k] - b.zMin[k]);
        if (b.zMin[k] > b.zMax[k] || !std::isfinite(b.zMin[k] - margin) || !std::isfinite(b.zMax[k] + margin)) {
            return bad("bad range [zMin, zMax]");
        }
    }
    return Status::success();
}

Result<uint32_t> latentTransitions(const LatentModelInfo& info, float dt, double& pending) {
    if (!(info.transitionDt > 0.0f)) return 1u;
    const double T = info.transitionDt;
    const double total = std::max(pending + double(dt), 0.0);
    // The margin absorbs the rounding of dt (two steps of 1/60 make one of 1/30); what it takes in
    // advance stays in `pending`, so that nothing drifts.
    const double count = std::floor(total / T + 1e-4);
    if (count > double(kMaxLatentTransitions)) {
        return Status::error(StatusCode::InvalidArgument,
                             "latent step: dt is too large for this model (learned transition: " +
                                 std::to_string(info.transitionDt) + ")");
    }
    pending = total - count * T;
    return static_cast<uint32_t>(count);
}

void packLatentState(const FluidState& s, float densityScale, float velocityScale, std::span<float> x) {
    const GridDims& d = s.dims;
    const float id = 1.0f / densityScale, iv = 1.0f / velocityScale;
    for (uint32_t z = 0; z < d.nz; ++z) {
        for (uint32_t y = 0; y < d.ny; ++y) {
            for (uint32_t xx = 0; xx < d.nx; ++xx) {
                const size_t c = d.cell(xx, y, z);
                x[4 * c + 0] = s.density[c] * id;
                x[4 * c + 1] = 0.5f * (s.u[d.uIndex(xx, y, z)] + s.u[d.uIndex(xx + 1, y, z)]) * iv;
                x[4 * c + 2] = 0.5f * (s.v[d.vIndex(xx, y, z)] + s.v[d.vIndex(xx, y + 1, z)]) * iv;
                x[4 * c + 3] = 0.5f * (s.w[d.wIndex(xx, y, z)] + s.w[d.wIndex(xx, y, z + 1)]) * iv;
            }
        }
    }
}

namespace {

// Cyclic Jacobi eigen-decomposition of a symmetric n x n matrix (row-major, destroyed).
// Eigenvectors are the columns of v.
void jacobiEigen(std::vector<double>& a, uint32_t n, std::vector<double>& evals, std::vector<double>& v) {
    v.assign(size_t(n) * n, 0.0);
    for (uint32_t i = 0; i < n; ++i) v[size_t(i) * n + i] = 1.0;
    for (uint32_t sweep = 0; sweep < 64u; ++sweep) {
        double off = 0.0, diag = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            diag += a[size_t(i) * n + i] * a[size_t(i) * n + i];
            for (uint32_t j = i + 1; j < n; ++j) off += a[size_t(i) * n + j] * a[size_t(i) * n + j];
        }
        if (off <= 1e-22 * std::max(diag, 1e-300)) break;
        for (uint32_t p = 0; p < n; ++p) {
            for (uint32_t q = p + 1; q < n; ++q) {
                const double apq = a[size_t(p) * n + q];
                if (std::fabs(apq) < 1e-300) continue;
                const double app = a[size_t(p) * n + p], aqq = a[size_t(q) * n + q];
                const double theta = (aqq - app) / (2.0 * apq);
                const double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
                for (uint32_t k = 0; k < n; ++k) {
                    const double akp = a[size_t(k) * n + p], akq = a[size_t(k) * n + q];
                    a[size_t(k) * n + p] = c * akp - s * akq;
                    a[size_t(k) * n + q] = s * akp + c * akq;
                }
                for (uint32_t k = 0; k < n; ++k) {
                    const double apk = a[size_t(p) * n + k], aqk = a[size_t(q) * n + k];
                    a[size_t(p) * n + k] = c * apk - s * aqk;
                    a[size_t(q) * n + k] = s * apk + c * aqk;
                }
                for (uint32_t k = 0; k < n; ++k) {
                    const double vkp = v[size_t(k) * n + p], vkq = v[size_t(k) * n + q];
                    v[size_t(k) * n + p] = c * vkp - s * vkq;
                    v[size_t(k) * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    evals.resize(n);
    for (uint32_t i = 0; i < n; ++i) evals[i] = a[size_t(i) * n + i];
}

float trilinear4(std::span<const float> x, const GridDims& d, uint32_t ch, float gx, float gy, float gz) {
    gx = clampGridCoord(gx, d.nx);
    gy = clampGridCoord(gy, d.ny);
    gz = clampGridCoord(gz, d.nz);
    const uint32_t x0 = uint32_t(gx), y0 = uint32_t(gy), z0 = uint32_t(gz);
    const uint32_t x1 = std::min(x0 + 1u, d.nx - 1u), y1 = std::min(y0 + 1u, d.ny - 1u), z1 = std::min(z0 + 1u, d.nz - 1u);
    const float tx = gx - float(x0), ty = gy - float(y0), tz = gz - float(z0);
    auto at = [&](uint32_t a, uint32_t b, uint32_t c) { return x[4 * size_t(d.cell(a, b, c)) + ch]; };
    auto lerp = [](float a, float b, float t) { return a + (b - a) * t; };
    const float c00 = lerp(at(x0, y0, z0), at(x1, y0, z0), tx);
    const float c10 = lerp(at(x0, y1, z0), at(x1, y1, z0), tx);
    const float c01 = lerp(at(x0, y0, z1), at(x1, y0, z1), tx);
    const float c11 = lerp(at(x0, y1, z1), at(x1, y1, z1), tx);
    return lerp(lerp(c00, c10, ty), lerp(c01, c11, ty), tz);
}

} // namespace

Status buildPcaBasis(std::span<const float> snaps, uint32_t T, uint64_t S, uint32_t K, LatentBasis& out) {
    if (T < 2u || S == 0u || K == 0u || K > kMaxLatentDim || snaps.size() < size_t(T) * S) {
        return Status::error(StatusCode::InvalidArgument, "buildPcaBasis: invalid arguments");
    }
    out = LatentBasis{};
    out.stateSize = S;
    out.mean.assign(S, 0.0f);
    {
        std::vector<double> mean(S, 0.0);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint64_t s = 0; s < S; ++s) mean[s] += snaps[size_t(t) * S + s];
        }
        for (uint64_t s = 0; s < S; ++s) out.mean[s] = float(mean[s] / T);
    }
    // Gram matrix of the centred snapshots.
    std::vector<double> g(size_t(T) * T, 0.0);
    cynnl::parallelFor(T, [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t i = b; i < e; ++i) {
            for (uint32_t j = 0; j <= i; ++j) {
                double acc = 0.0;
                const float* xi = snaps.data() + size_t(i) * S;
                const float* xj = snaps.data() + size_t(j) * S;
                for (uint64_t s = 0; s < S; ++s) {
                    acc += double(xi[s] - out.mean[s]) * double(xj[s] - out.mean[s]);
                }
                g[size_t(i) * T + j] = acc;
            }
        }
    }, 1u);
    for (uint32_t i = 0; i < T; ++i) {
        for (uint32_t j = i + 1; j < T; ++j) g[size_t(i) * T + j] = g[size_t(j) * T + i];
    }
    std::vector<double> evals, evecs;
    jacobiEigen(g, T, evals, evecs);
    std::vector<uint32_t> order(T);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return evals[a] > evals[b]; });
    const double tol = std::max(evals[order[0]], 0.0) * 1e-10;
    uint32_t k = 0;
    while (k < K && k < T && evals[order[k]] > tol) ++k;
    if (k == 0) return Status::error(StatusCode::InvalidArgument, "buildPcaBasis: snapshots have no variance");
    out.latentDim = k;
    out.basis.assign(size_t(k) * S, 0.0f);
    out.eigenvalues.resize(k);
    cynnl::parallelFor(k, [&](uint32_t b, uint32_t e, uint32_t) {
        std::vector<double> row(S);
        for (uint32_t r = b; r < e; ++r) {
            const uint32_t col = order[r];
            std::fill(row.begin(), row.end(), 0.0);
            for (uint32_t t = 0; t < T; ++t) {
                const double c = evecs[size_t(t) * T + col];
                const float* xt = snaps.data() + size_t(t) * S;
                for (uint64_t s = 0; s < S; ++s) row[s] += c * double(xt[s] - out.mean[s]);
            }
            const double inv = 1.0 / std::sqrt(evals[col]);
            for (uint64_t s = 0; s < S; ++s) out.basis[size_t(r) * S + s] = float(row[s] * inv);
        }
    }, 1u);
    for (uint32_t r = 0; r < k; ++r) out.eigenvalues[r] = float(evals[order[r]] / T);
    // Latent statistics of the snapshots.
    out.zMin.assign(k, 3.0e38f);
    out.zMax.assign(k, -3.0e38f);
    out.zStd.assign(k, 0.0f);
    out.dStd.assign(k, 1.0f);
    std::vector<float> z(k);
    std::vector<double> sum(k, 0.0), sum2(k, 0.0);
    for (uint32_t t = 0; t < T; ++t) {
        encodeLatent(out, snaps.subspan(size_t(t) * S, S), z);
        for (uint32_t r = 0; r < k; ++r) {
            out.zMin[r] = std::min(out.zMin[r], z[r]);
            out.zMax[r] = std::max(out.zMax[r], z[r]);
            sum[r] += z[r];
            sum2[r] += double(z[r]) * z[r];
        }
    }
    for (uint32_t r = 0; r < k; ++r) {
        const double m = sum[r] / T;
        out.zStd[r] = float(std::sqrt(std::max(sum2[r] / T - m * m, 1e-12)));
    }
    return Status::success();
}

void encodeLatent(const LatentBasis& b, std::span<const float> x, std::span<float> z) {
    for (uint32_t k = 0; k < b.latentDim; ++k) {
        double acc = 0.0;
        const float* row = b.basis.data() + size_t(k) * b.stateSize;
        for (uint64_t s = 0; s < b.stateSize; ++s) acc += double(row[s]) * double(x[s] - b.mean[s]);
        z[k] = float(acc);
    }
}

void decodeLatent(const LatentBasis& b, std::span<const float> z, std::span<float> x) {
    for (uint64_t s = 0; s < b.stateSize; ++s) {
        float acc = b.mean[s];
        for (uint32_t k = 0; k < b.latentDim; ++k) acc += z[k] * b.basis[size_t(k) * b.stateSize + s];
        x[s] = acc;
    }
}

void decodeLatentToGrid(const LatentModelInfo& info, const LatentBasis& b, std::span<const float> z,
                        const GridDims& outDims, std::span<float> density, std::span<float> velocity3) {
    std::vector<float> x(b.stateSize);
    decodeLatent(b, z, x);
    const GridDims ld = info.latentDims;
    const float sx = float(ld.nx) / float(outDims.nx), sy = float(ld.ny) / float(outDims.ny),
                sz = float(ld.nz) / float(outDims.nz);
    cynnl::parallelFor(outDims.nz, [&](uint32_t zb, uint32_t ze, uint32_t) {
        for (uint32_t k = zb; k < ze; ++k) {
            for (uint32_t j = 0; j < outDims.ny; ++j) {
                for (uint32_t i = 0; i < outDims.nx; ++i) {
                    const float gx = (float(i) + 0.5f) * sx - 0.5f;
                    const float gy = (float(j) + 0.5f) * sy - 0.5f;
                    const float gz = (float(k) + 0.5f) * sz - 0.5f;
                    const size_t c = outDims.cell(i, j, k);
                    density[c] = std::max(0.0f, trilinear4(x, ld, 0, gx, gy, gz) * info.densityScale);
                    if (!velocity3.empty()) {
                        velocity3[3 * c + 0] = trilinear4(x, ld, 1, gx, gy, gz) * info.velocityScale;
                        velocity3[3 * c + 1] = trilinear4(x, ld, 2, gx, gy, gz) * info.velocityScale;
                        velocity3[3 * c + 2] = trilinear4(x, ld, 3, gx, gy, gz) * info.velocityScale;
                    }
                }
            }
        }
    }, 1u);
}

void latentStepperInput(const LatentBasis& b, std::span<const float> z, const LatentControls& c,
                        std::span<float> in) {
    for (uint32_t k = 0; k < b.latentDim; ++k) in[k] = z[k] / b.zStd[k];
    const auto cv = c.values();
    for (uint32_t j = 0; j < kLatentControlDim; ++j) in[b.latentDim + j] = cv[j];
}

void latentStep(const cynnl::CpuNetwork& stepper, const LatentModelInfo& info, const LatentBasis& b,
                std::span<float> z, const LatentControls& c, bool fp16) {
    const uint32_t K = b.latentDim;
    std::vector<float> in(K + kLatentControlDim), out(K);
    latentStepperInput(b, z, c, in);
    stepper.infer(in, out, 1u, true, fp16 ? cynnl::CpuPrecisionMode::Fp16Emulated : cynnl::CpuPrecisionMode::Fp32, 0);
    for (uint32_t k = 0; k < K; ++k) {
        const float range = b.zMax[k] - b.zMin[k];
        const float lo = b.zMin[k] - info.clampMargin * range, hi = b.zMax[k] + info.clampMargin * range;
        const float zn = z[k] + b.dStd[k] * out[k];
        z[k] = std::clamp(std::isfinite(zn) ? zn : z[k], lo, hi);
    }
}

} // namespace cynfs
