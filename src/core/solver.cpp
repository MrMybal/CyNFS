// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Advection, sources and body forces of the CPU reference (cpu_session.hpp). The Slang kernels
// nfs_advect.slang / nfs_forces.slang implement the same formulas in the same order.

#include "cynfs/core/cpu_session.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <cmath>

namespace cynfs {

namespace {

struct FieldDesc {
    uint32_t sx, sy, sz;
    float ox, oy, oz; // position of element (0,0,0) in cells
};

FieldDesc fieldDesc(const GridDims& d, uint32_t which) {
    switch (which) {
    case 0: return {d.nx + 1, d.ny, d.nz, 0.0f, 0.5f, 0.5f};
    case 1: return {d.nx, d.ny + 1, d.nz, 0.5f, 0.0f, 0.5f};
    case 2: return {d.nx, d.ny, d.nz + 1, 0.5f, 0.5f, 0.0f};
    default: return {d.nx, d.ny, d.nz, 0.5f, 0.5f, 0.5f};
    }
}

inline Float3 backtrace(const FluidState& vel, float px, float py, float pz, float dt) noexcept {
    const Float3 v1 = sampleVelocity(vel, px, py, pz);
    const float mx = px - 0.5f * dt * v1.x, my = py - 0.5f * dt * v1.y, mz = pz - 0.5f * dt * v1.z;
    const Float3 v2 = sampleVelocity(vel, mx, my, mz);
    return {px - dt * v2.x, py - dt * v2.y, pz - dt * v2.z};
}

// Min / max of the 8 samples trilinear interpolation reads at grid coordinates g (clamped).
inline void cornerMinMax(std::span<const float> a, const FieldDesc& f, float gx, float gy, float gz, float& mn,
                         float& mx) noexcept {
    gx = std::clamp(gx, 0.0f, float(f.sx - 1));
    gy = std::clamp(gy, 0.0f, float(f.sy - 1));
    gz = std::clamp(gz, 0.0f, float(f.sz - 1));
    const uint32_t x0 = uint32_t(gx), y0 = uint32_t(gy), z0 = uint32_t(gz);
    const uint32_t x1 = std::min(x0 + 1u, f.sx - 1u), y1 = std::min(y0 + 1u, f.sy - 1u), z1 = std::min(z0 + 1u, f.sz - 1u);
    const uint32_t xs[2] = {x0, x1}, ys[2] = {y0, y1}, zs[2] = {z0, z1};
    mn = 3.0e38f;
    mx = -3.0e38f;
    for (uint32_t k = 0; k < 8u; ++k) {
        const float v = a[size_t(xs[k & 1u]) + size_t(f.sx) * (size_t(ys[(k >> 1) & 1u]) + size_t(f.sy) * size_t(zs[k >> 2]))];
        mn = std::min(mn, v);
        mx = std::max(mx, v);
    }
}

template <typename Fn>
void forElements(const FieldDesc& f, Fn&& fn) {
    cynnl::parallelFor(f.sz, [&](uint32_t zb, uint32_t ze, uint32_t) {
        for (uint32_t z = zb; z < ze; ++z) {
            for (uint32_t y = 0; y < f.sy; ++y) {
                for (uint32_t x = 0; x < f.sx; ++x) {
                    fn(x, y, z, size_t(x) + size_t(f.sx) * (size_t(y) + size_t(f.sy) * size_t(z)));
                }
            }
        }
    }, 1u);
}

void advectField(const FluidState& vel, const FieldDesc& f, std::span<const float> src, std::span<float> hat,
                 std::span<float> tilde, std::span<float> dst, const SimParams& prm, float decay) {
    const float dt = prm.dt;
    // Pass 1: semi-Lagrangian forward step.
    forElements(f, [&](uint32_t x, uint32_t y, uint32_t z, size_t i) {
        const Float3 b = backtrace(vel, float(x) + f.ox, float(y) + f.oy, float(z) + f.oz, dt);
        hat[i] = trilinearSample(src, f.sx, f.sy, f.sz, b.x - f.ox, b.y - f.oy, b.z - f.oz);
    });
    if (prm.advection == AdvectionScheme::SemiLagrangian) {
        forElements(f, [&](uint32_t, uint32_t, uint32_t, size_t i) { dst[i] = hat[i] * decay; });
        return;
    }
    // Pass 2: backward step of the forward result.
    forElements(f, [&](uint32_t x, uint32_t y, uint32_t z, size_t i) {
        const Float3 b = backtrace(vel, float(x) + f.ox, float(y) + f.oy, float(z) + f.oz, -dt);
        tilde[i] = trilinearSample(hat, f.sx, f.sy, f.sz, b.x - f.ox, b.y - f.oy, b.z - f.oz);
    });
    // Pass 3: MacCormack correction, clamped to the forward stencil (Selle et al. 2008).
    forElements(f, [&](uint32_t x, uint32_t y, uint32_t z, size_t i) {
        const Float3 b = backtrace(vel, float(x) + f.ox, float(y) + f.oy, float(z) + f.oz, dt);
        float mn, mx;
        cornerMinMax(src, f, b.x - f.ox, b.y - f.oy, b.z - f.oz, mn, mx);
        const float corrected = hat[i] + 0.5f * (src[i] - tilde[i]);
        dst[i] = std::clamp(corrected, mn, mx) * decay;
    });
}

inline bool insideSource(const SourceDesc& s, float px, float py, float pz) noexcept {
    const float dx = px - s.centerX, dy = py - s.centerY, dz = pz - s.centerZ;
    return s.enabled != 0u && dx * dx + dy * dy + dz * dz <= s.radius * s.radius;
}

} // namespace

void advectState(const FluidState& src, FluidState& dst, const SimParams& prm, FluidState& hat, FluidState& tilde) {
    const GridDims& d = src.dims;
    if (!dst.matches(d)) dst.resize(d);
    if (!hat.matches(d)) hat.resize(d);
    if (!tilde.matches(d)) tilde.resize(d);
    const float dv = 1.0f / (1.0f + prm.dt * prm.velocityDissipation);
    const float dd = 1.0f / (1.0f + prm.dt * prm.densityDissipation);
    const float dT = 1.0f / (1.0f + prm.dt * prm.temperatureDissipation);
    advectField(src, fieldDesc(d, 0), src.u, hat.u, tilde.u, dst.u, prm, dv);
    advectField(src, fieldDesc(d, 1), src.v, hat.v, tilde.v, dst.v, prm, dv);
    advectField(src, fieldDesc(d, 2), src.w, hat.w, tilde.w, dst.w, prm, dv);
    advectField(src, fieldDesc(d, 3), src.density, hat.density, tilde.density, dst.density, prm, dd);
    advectField(src, fieldDesc(d, 3), src.temperature, hat.temperature, tilde.temperature, dst.temperature, prm, dT);
}

void applySourcesAndForces(FluidState& s, const ObstacleField& obs, std::span<const SourceDesc> sources,
                           const SimParams& prm, std::vector<float>& vort) {
    const GridDims& d = s.dims;
    const size_t nSrc = std::min<size_t>(sources.size(), kMaxSources);
    const bool confine = prm.vorticityEpsilon > 0.0f;
    // 1. Vorticity of the incoming velocity (before any change), as the GPU does.
    if (confine) {
        vort.resize(d.cellCount() * 4u);
        computeVorticity(s, vort);
    }
    // 2. Scalar injection.
    cynnl::parallelFor(d.nz, [&](uint32_t zb, uint32_t ze, uint32_t) {
        for (uint32_t z = zb; z < ze; ++z) {
            for (uint32_t y = 0; y < d.ny; ++y) {
                for (uint32_t x = 0; x < d.nx; ++x) {
                    const uint32_t c = d.cell(x, y, z);
                    if (obs.solidId[c] != 0u) continue;
                    for (size_t i = 0; i < nSrc; ++i) {
                        if (insideSource(sources[i], float(x) + 0.5f, float(y) + 0.5f, float(z) + 0.5f)) {
                            s.density[c] = std::max(s.density[c], sources[i].density);
                            s.temperature[c] = std::max(s.temperature[c], sources[i].temperature);
                        }
                    }
                }
            }
        }
    }, 1u);

    // Cell force (buoyancy along +Y and vorticity confinement), 0 in solid cells.
    auto cellForce = [&](uint32_t x, uint32_t y, uint32_t z, uint32_t comp) -> float {
        const uint32_t c = d.cell(x, y, z);
        if (obs.solidId[c] != 0u) return 0.0f;
        float f = 0.0f;
        if (comp == 1u) {
            f += -prm.buoyancyDensity * s.density[c] + prm.buoyancyTemperature * (s.temperature[c] - prm.ambientTemperature);
        }
        if (confine) {
            const uint32_t x0 = x > 0 ? x - 1 : x, x1 = x + 1 < d.nx ? x + 1 : x;
            const uint32_t y0 = y > 0 ? y - 1 : y, y1 = y + 1 < d.ny ? y + 1 : y;
            const uint32_t z0 = z > 0 ? z - 1 : z, z1 = z + 1 < d.nz ? z + 1 : z;
            const float gx = (vort[4 * size_t(d.cell(x1, y, z)) + 3] - vort[4 * size_t(d.cell(x0, y, z)) + 3]) / float(x1 - x0);
            const float gy = (vort[4 * size_t(d.cell(x, y1, z)) + 3] - vort[4 * size_t(d.cell(x, y0, z)) + 3]) / float(y1 - y0);
            const float gz = (vort[4 * size_t(d.cell(x, y, z1)) + 3] - vort[4 * size_t(d.cell(x, y, z0)) + 3]) / float(z1 - z0);
            const float len = std::sqrt(gx * gx + gy * gy + gz * gz) + 1e-6f;
            const float nx = gx / len, ny = gy / len, nz = gz / len;
            const float wx = vort[4 * size_t(c) + 0], wy = vort[4 * size_t(c) + 1], wz = vort[4 * size_t(c) + 2];
            const float fx = ny * wz - nz * wy, fy = nz * wx - nx * wz, fz = nx * wy - ny * wx;
            f += prm.vorticityEpsilon * (comp == 0u ? fx : (comp == 1u ? fy : fz));
        }
        return f;
    };

    // 3. Faces: source velocity inside an emitter, otherwise dt * (average of the two cell forces).
    auto faces = [&](uint32_t comp, std::span<float> arr) {
        const FieldDesc f = fieldDesc(d, comp);
        forElements(f, [&](uint32_t x, uint32_t y, uint32_t z, size_t i) {
            const float px = float(x) + f.ox, py = float(y) + f.oy, pz = float(z) + f.oz;
            for (size_t k = 0; k < nSrc; ++k) {
                if (insideSource(sources[k], px, py, pz)) {
                    arr[i] = comp == 0u ? sources[k].velX : (comp == 1u ? sources[k].velY : sources[k].velZ);
                    return;
                }
            }
            if (comp != 1u && !confine) return;
            const uint32_t n = comp == 0u ? d.nx : (comp == 1u ? d.ny : d.nz);
            const uint32_t idx = comp == 0u ? x : (comp == 1u ? y : z);
            if (idx == 0u || idx == n) return; // domain-boundary faces: boundary conditions
            const uint32_t ax = comp == 0u ? x - 1 : x, ay = comp == 1u ? y - 1 : y, az = comp == 2u ? z - 1 : z;
            const float fa = cellForce(ax, ay, az, comp);
            const float fb = cellForce(x, y, z, comp);
            arr[i] += prm.dt * 0.5f * (fa + fb);
        });
    };
    faces(0, s.u);
    faces(1, s.v);
    faces(2, s.w);
}

} // namespace cynfs
