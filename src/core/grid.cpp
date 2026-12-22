// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "cynfs/core/grid.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <bit>
#include <cmath>

namespace cynfs {

namespace {

template <typename Fn>
void forSlices(uint32_t nz, Fn&& fn) {
    cynnl::parallelFor(nz, [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t z = b; z < e; ++z) fn(z);
    }, 1u);
}

inline float lerpf(float a, float b, float t) noexcept { return a + (b - a) * t; }

// Trilinear interpolation of an array of dims (sx, sy, sz) at grid coordinates (gx, gy, gz)
// (sample i sits at coordinate i), clamped to the array. Mirrors cynfsTrilinear in cynfs.slang.
float trilinear(std::span<const float> a, uint32_t sx, uint32_t sy, uint32_t sz, float gx, float gy,
                float gz) noexcept {
    gx = clampGridCoord(gx, sx);
    gy = clampGridCoord(gy, sy);
    gz = clampGridCoord(gz, sz);
    const uint32_t x0 = uint32_t(gx), y0 = uint32_t(gy), z0 = uint32_t(gz);
    const uint32_t x1 = std::min(x0 + 1u, sx - 1u), y1 = std::min(y0 + 1u, sy - 1u), z1 = std::min(z0 + 1u, sz - 1u);
    const float tx = gx - float(x0);
    const float ty = gy - float(y0);
    const float tz = gz - float(z0);
    auto at = [&](uint32_t x, uint32_t y, uint32_t z) { return a[size_t(x) + size_t(sx) * (size_t(y) + size_t(sy) * size_t(z))]; };
    const float c00 = lerpf(at(x0, y0, z0), at(x1, y0, z0), tx);
    const float c10 = lerpf(at(x0, y1, z0), at(x1, y1, z0), tx);
    const float c01 = lerpf(at(x0, y0, z1), at(x1, y0, z1), tx);
    const float c11 = lerpf(at(x0, y1, z1), at(x1, y1, z1), tx);
    return lerpf(lerpf(c00, c10, ty), lerpf(c01, c11, ty), tz);
}

} // namespace

float trilinearSample(std::span<const float> a, uint32_t sx, uint32_t sy, uint32_t sz, float gx, float gy,
                      float gz) noexcept {
    return trilinear(a, sx, sy, sz, gx, gy, gz);
}

void FluidState::resize(const GridDims& d) {
    dims = d;
    u.assign(d.uCount(), 0.0f);
    v.assign(d.vCount(), 0.0f);
    w.assign(d.wCount(), 0.0f);
    density.assign(d.cellCount(), 0.0f);
    temperature.assign(d.cellCount(), 0.0f);
}

bool FluidState::matches(const GridDims& d) const noexcept {
    return dims == d && u.size() == d.uCount() && v.size() == d.vCount() && w.size() == d.wCount() &&
           density.size() == d.cellCount() && temperature.size() == d.cellCount();
}

void FluidState::clear() {
    std::fill(u.begin(), u.end(), 0.0f);
    std::fill(v.begin(), v.end(), 0.0f);
    std::fill(w.begin(), w.end(), 0.0f);
    std::fill(density.begin(), density.end(), 0.0f);
    std::fill(temperature.begin(), temperature.end(), 0.0f);
}

bool isFinite(std::span<const float> values) noexcept {
    // Integer test of the exponent bits, without a branch per value.
    uint32_t bad = 0u;
    for (float v : values) bad |= uint32_t((std::bit_cast<uint32_t>(v) & 0x7F800000u) == 0x7F800000u);
    return bad == 0u;
}

bool isFinite(const FluidState& s) noexcept {
    return isFinite(s.u) && isFinite(s.v) && isFinite(s.w) && isFinite(s.density) && isFinite(s.temperature);
}

bool pointInObstacle(const ObstacleDesc& o, float px, float py, float pz) noexcept {
    const float dx = px - o.centerX;
    const float dy = py - o.centerY;
    const float dz = pz - o.centerZ;
    switch (static_cast<ObstacleShape>(o.shape)) {
    case ObstacleShape::Sphere: return dx * dx + dy * dy + dz * dz <= o.sizeX * o.sizeX;
    case ObstacleShape::CylinderZ: return dx * dx + dy * dy <= o.sizeX * o.sizeX;
    case ObstacleShape::Box: return std::fabs(dx) <= o.sizeX && std::fabs(dy) <= o.sizeY && std::fabs(dz) <= o.sizeZ;
    }
    return false;
}

void buildObstacleField(const GridDims& dims, std::span<const ObstacleDesc> obstacles,
                        std::span<const uint8_t> userMask, ObstacleField& out) {
    out.dims = dims;
    out.solidId.assign(dims.cellCount(), 0u);
    const size_t count = std::min<size_t>(obstacles.size(), kMaxObstacles);
    out.obstacles.assign(obstacles.begin(), obstacles.begin() + static_cast<std::ptrdiff_t>(count));
    const bool hasUser = userMask.size() >= dims.cellCount();
    forSlices(dims.nz, [&](uint32_t z) {
        for (uint32_t y = 0; y < dims.ny; ++y) {
            for (uint32_t x = 0; x < dims.nx; ++x) {
                const uint32_t c = dims.cell(x, y, z);
                uint32_t id = 0u;
                if (hasUser && userMask[c] != 0u) {
                    id = kUserSolidId;
                } else {
                    const float px = float(x) + 0.5f, py = float(y) + 0.5f, pz = float(z) + 0.5f;
                    for (size_t i = 0; i < count; ++i) {
                        if (pointInObstacle(out.obstacles[i], px, py, pz)) {
                            id = uint32_t(i) + 1u;
                            break;
                        }
                    }
                }
                out.solidId[c] = id;
            }
        }
    });
}

Float3 solidVelocity(const ObstacleField& field, uint32_t id) noexcept {
    if (id == 0u || id == kUserSolidId || id > field.obstacles.size()) return {};
    const ObstacleDesc& o = field.obstacles[id - 1u];
    return {o.velX, o.velY, o.velZ};
}

CellStencil cellStencil(const GridDims& d, const ObstacleField& obs, uint32_t openMask, uint32_t x, uint32_t y,
                        uint32_t z) noexcept {
    CellStencil s{};
    if (obs.solidId[d.cell(x, y, z)] != 0u) return s;
    auto visit = [&](uint32_t bit, bool inside, uint32_t nx, uint32_t ny, uint32_t nz) {
        if (inside) {
            if (obs.solidId[d.cell(nx, ny, nz)] == 0u) {
                s.fluidNeighbors |= 1u << bit;
                ++s.diag;
            }
        } else if ((openMask >> bit) & 1u) {
            ++s.diag;
        }
    };
    visit(0, x > 0, x - 1, y, z);
    visit(1, x + 1 < d.nx, x + 1, y, z);
    visit(2, y > 0, x, y - 1, z);
    visit(3, y + 1 < d.ny, x, y + 1, z);
    visit(4, z > 0, x, y, z - 1);
    visit(5, z + 1 < d.nz, x, y, z + 1);
    return s;
}

void buildPoissonSystem(const GridDims& d, const ObstacleField& obs, uint32_t openMask, PoissonSystem& out) {
    out.dims = d;
    out.stencils.resize(d.cellCount());
    forSlices(d.nz, [&](uint32_t z) {
        for (uint32_t y = 0; y < d.ny; ++y) {
            for (uint32_t x = 0; x < d.nx; ++x) {
                out.stencils[d.cell(x, y, z)] = cellStencil(d, obs, openMask, x, y, z);
            }
        }
    });
    out.hasDirichlet = false;
    out.fluidCells = 0;
    for (uint32_t i = 0; i < out.stencils.size(); ++i) {
        const CellStencil& s = out.stencils[i];
        if (obs.solidId[i] != 0u) continue;
        ++out.fluidCells;
        if (s.diag > uint32_t(std::popcount(s.fluidNeighbors))) out.hasDirichlet = true;
    }
}

template <typename T>
static void applyPoissonT(const PoissonSystem& sys, std::span<const T> p, std::span<T> out) {
    const GridDims& d = sys.dims;
    forSlices(d.nz, [&](uint32_t z) {
        for (uint32_t y = 0; y < d.ny; ++y) {
            for (uint32_t x = 0; x < d.nx; ++x) {
                const uint32_t c = d.cell(x, y, z);
                const CellStencil s = sys.stencils[c];
                if (s.diag == 0u) {
                    out[c] = T(0);
                    continue;
                }
                T sum = T(0);
                if (s.fluidNeighbors & 1u) sum += p[c - 1u];
                if (s.fluidNeighbors & 2u) sum += p[c + 1u];
                if (s.fluidNeighbors & 4u) sum += p[c - d.nx];
                if (s.fluidNeighbors & 8u) sum += p[c + d.nx];
                if (s.fluidNeighbors & 16u) sum += p[c - d.nx * d.ny];
                if (s.fluidNeighbors & 32u) sum += p[c + d.nx * d.ny];
                out[c] = T(s.diag) * p[c] - sum;
            }
        }
    });
}

void applyPoisson(const PoissonSystem& sys, std::span<const float> p, std::span<float> out) {
    applyPoissonT<float>(sys, p, out);
}
void applyPoisson(const PoissonSystem& sys, std::span<const double> p, std::span<double> out) {
    applyPoissonT<double>(sys, p, out);
}

namespace {

// Boundary value of one face whose two sides are `a` (negative side) and `b` (positive side);
// `aInside` / `bInside` tell whether each side is a domain cell. Returns true when the face value is
// prescribed (solid / wall / inflow) and writes it to `value`.
bool prescribedFace(const ObstacleField& obs, const DomainBoundary& bnd, uint32_t component, bool aInside,
                    uint32_t a, bool bInside, uint32_t b, float& value) {
    auto comp = [component](Float3 v) { return component == 0 ? v.x : (component == 1 ? v.y : v.z); };
    if (!aInside || !bInside) {
        const uint32_t faceIdx = component * 2u + (aInside ? 1u : 0u); // missing negative side -> Neg face
        const BoundaryType t = bnd.faces[faceIdx];
        const uint32_t inner = aInside ? a : b;
        if (t == BoundaryType::Wall) {
            value = 0.0f;
            return true;
        }
        if (t == BoundaryType::Inflow) {
            value = comp(bnd.inflowVelocity);
            return true;
        }
        const uint32_t id = obs.solidId[inner];
        if (id != 0u) {
            value = comp(solidVelocity(obs, id));
            return true;
        }
        return false;
    }
    const uint32_t ia = obs.solidId[a];
    const uint32_t ib = obs.solidId[b];
    if (ia == 0u && ib == 0u) return false;
    if (ia != 0u && ib != 0u) {
        value = 0.5f * (comp(solidVelocity(obs, ia)) + comp(solidVelocity(obs, ib)));
    } else {
        value = comp(solidVelocity(obs, ia != 0u ? ia : ib));
    }
    return true;
}

} // namespace

void enforceVelocityBoundaries(FluidState& s, const ObstacleField& obs, const DomainBoundary& bnd) {
    const GridDims& d = s.dims;
    forSlices(d.nz + 1u, [&](uint32_t z) {
        float val = 0.0f;
        if (z < d.nz) {
            for (uint32_t y = 0; y < d.ny; ++y) {
                for (uint32_t x = 0; x <= d.nx; ++x) {
                    const bool aIn = x > 0, bIn = x < d.nx;
                    if (prescribedFace(obs, bnd, 0, aIn, aIn ? d.cell(x - 1, y, z) : 0u, bIn, bIn ? d.cell(x, y, z) : 0u, val)) {
                        s.u[d.uIndex(x, y, z)] = val;
                    }
                }
            }
            for (uint32_t y = 0; y <= d.ny; ++y) {
                for (uint32_t x = 0; x < d.nx; ++x) {
                    const bool aIn = y > 0, bIn = y < d.ny;
                    if (prescribedFace(obs, bnd, 1, aIn, aIn ? d.cell(x, y - 1, z) : 0u, bIn, bIn ? d.cell(x, y, z) : 0u, val)) {
                        s.v[d.vIndex(x, y, z)] = val;
                    }
                }
            }
        }
        for (uint32_t y = 0; y < d.ny; ++y) {
            for (uint32_t x = 0; x < d.nx; ++x) {
                const bool aIn = z > 0, bIn = z < d.nz;
                if (prescribedFace(obs, bnd, 2, aIn, aIn ? d.cell(x, y, z - 1) : 0u, bIn, bIn ? d.cell(x, y, z) : 0u, val)) {
                    s.w[d.wIndex(x, y, z)] = val;
                }
            }
        }
    });
}

void zeroScalarsInSolids(FluidState& s, const ObstacleField& obs) {
    for (size_t c = 0; c < s.density.size(); ++c) {
        if (obs.solidId[c] != 0u) {
            s.density[c] = 0.0f;
            s.temperature[c] = 0.0f;
        }
    }
}

void computeDivergence(const FluidState& s, const ObstacleField& obs, std::span<float> div) {
    const GridDims& d = s.dims;
    forSlices(d.nz, [&](uint32_t z) {
        for (uint32_t y = 0; y < d.ny; ++y) {
            for (uint32_t x = 0; x < d.nx; ++x) {
                const uint32_t c = d.cell(x, y, z);
                if (obs.solidId[c] != 0u) {
                    div[c] = 0.0f;
                    continue;
                }
                div[c] = (s.u[d.uIndex(x + 1, y, z)] - s.u[d.uIndex(x, y, z)]) +
                         (s.v[d.vIndex(x, y + 1, z)] - s.v[d.vIndex(x, y, z)]) +
                         (s.w[d.wIndex(x, y, z + 1)] - s.w[d.wIndex(x, y, z)]);
            }
        }
    });
}

DivergenceStats divergenceStats(std::span<const float> div, const ObstacleField& obs) {
    DivergenceStats st{};
    double sum2 = 0.0;
    for (size_t c = 0; c < div.size(); ++c) {
        if (obs.solidId[c] != 0u) continue;
        const double v = div[c];
        st.maxAbs = std::max(st.maxAbs, std::fabs(v));
        sum2 += v * v;
        ++st.fluidCells;
    }
    st.rms = st.fluidCells ? std::sqrt(sum2 / st.fluidCells) : 0.0;
    return st;
}

void subtractPressureGradient(FluidState& s, const ObstacleField& obs, const DomainBoundary& bnd,
                              std::span<const float> p) {
    const GridDims& d = s.dims;
    const uint32_t open = bnd.openMask();
    auto fluid = [&](uint32_t c) { return obs.solidId[c] == 0u; };
    forSlices(d.nz + 1u, [&](uint32_t z) {
        if (z < d.nz) {
            for (uint32_t y = 0; y < d.ny; ++y) {
                for (uint32_t x = 0; x <= d.nx; ++x) {
                    float pa = 0.0f, pb = 0.0f;
                    bool ok = false;
                    if (x > 0 && x < d.nx) {
                        const uint32_t a = d.cell(x - 1, y, z), b = d.cell(x, y, z);
                        ok = fluid(a) && fluid(b);
                        pa = p[a];
                        pb = p[b];
                    } else if (x == 0) {
                        const uint32_t b = d.cell(0, y, z);
                        ok = ((open >> 0) & 1u) && fluid(b);
                        pb = p[b];
                    } else {
                        const uint32_t a = d.cell(d.nx - 1, y, z);
                        ok = ((open >> 1) & 1u) && fluid(a);
                        pa = p[a];
                    }
                    if (ok) s.u[d.uIndex(x, y, z)] -= pb - pa;
                }
            }
            for (uint32_t y = 0; y <= d.ny; ++y) {
                for (uint32_t x = 0; x < d.nx; ++x) {
                    float pa = 0.0f, pb = 0.0f;
                    bool ok = false;
                    if (y > 0 && y < d.ny) {
                        const uint32_t a = d.cell(x, y - 1, z), b = d.cell(x, y, z);
                        ok = fluid(a) && fluid(b);
                        pa = p[a];
                        pb = p[b];
                    } else if (y == 0) {
                        const uint32_t b = d.cell(x, 0, z);
                        ok = ((open >> 2) & 1u) && fluid(b);
                        pb = p[b];
                    } else {
                        const uint32_t a = d.cell(x, d.ny - 1, z);
                        ok = ((open >> 3) & 1u) && fluid(a);
                        pa = p[a];
                    }
                    if (ok) s.v[d.vIndex(x, y, z)] -= pb - pa;
                }
            }
        }
        for (uint32_t y = 0; y < d.ny; ++y) {
            for (uint32_t x = 0; x < d.nx; ++x) {
                float pa = 0.0f, pb = 0.0f;
                bool ok = false;
                if (z > 0 && z < d.nz) {
                    const uint32_t a = d.cell(x, y, z - 1), b = d.cell(x, y, z);
                    ok = fluid(a) && fluid(b);
                    pa = p[a];
                    pb = p[b];
                } else if (z == 0) {
                    const uint32_t b = d.cell(x, y, 0);
                    ok = ((open >> 4) & 1u) && fluid(b);
                    pb = p[b];
                } else {
                    const uint32_t a = d.cell(x, y, d.nz - 1);
                    ok = ((open >> 5) & 1u) && fluid(a);
                    pa = p[a];
                }
                if (ok) s.w[d.wIndex(x, y, z)] -= pb - pa;
            }
        }
    });
}

float sampleU(const FluidState& s, std::span<const float> u, float px, float py, float pz) noexcept {
    return trilinear(u, s.dims.nx + 1, s.dims.ny, s.dims.nz, px, py - 0.5f, pz - 0.5f);
}
float sampleV(const FluidState& s, std::span<const float> v, float px, float py, float pz) noexcept {
    return trilinear(v, s.dims.nx, s.dims.ny + 1, s.dims.nz, px - 0.5f, py, pz - 0.5f);
}
float sampleW(const FluidState& s, std::span<const float> w, float px, float py, float pz) noexcept {
    return trilinear(w, s.dims.nx, s.dims.ny, s.dims.nz + 1, px - 0.5f, py - 0.5f, pz);
}
float sampleCell(const GridDims& d, std::span<const float> c, float px, float py, float pz) noexcept {
    return trilinear(c, d.nx, d.ny, d.nz, px - 0.5f, py - 0.5f, pz - 0.5f);
}
Float3 sampleVelocity(const FluidState& s, float px, float py, float pz) noexcept {
    return {sampleU(s, s.u, px, py, pz), sampleV(s, s.v, px, py, pz), sampleW(s, s.w, px, py, pz)};
}

void cellCenteredVelocity(const FluidState& s, std::span<float> out3) {
    const GridDims& d = s.dims;
    forSlices(d.nz, [&](uint32_t z) {
        for (uint32_t y = 0; y < d.ny; ++y) {
            for (uint32_t x = 0; x < d.nx; ++x) {
                const uint32_t c = d.cell(x, y, z);
                out3[3 * size_t(c) + 0] = 0.5f * (s.u[d.uIndex(x, y, z)] + s.u[d.uIndex(x + 1, y, z)]);
                out3[3 * size_t(c) + 1] = 0.5f * (s.v[d.vIndex(x, y, z)] + s.v[d.vIndex(x, y + 1, z)]);
                out3[3 * size_t(c) + 2] = 0.5f * (s.w[d.wIndex(x, y, z)] + s.w[d.wIndex(x, y, z + 1)]);
            }
        }
    });
}

void computeVorticity(const FluidState& s, std::span<float> out4) {
    const GridDims& d = s.dims;
    // Cell-centred velocity computed on the fly (same formulas as the GPU kernel).
    auto vel = [&](uint32_t x, uint32_t y, uint32_t z) -> Float3 {
        return {0.5f * (s.u[d.uIndex(x, y, z)] + s.u[d.uIndex(x + 1, y, z)]),
                0.5f * (s.v[d.vIndex(x, y, z)] + s.v[d.vIndex(x, y + 1, z)]),
                0.5f * (s.w[d.wIndex(x, y, z)] + s.w[d.wIndex(x, y, z + 1)])};
    };
    forSlices(d.nz, [&](uint32_t z) {
        for (uint32_t y = 0; y < d.ny; ++y) {
            for (uint32_t x = 0; x < d.nx; ++x) {
                const uint32_t x0 = x > 0 ? x - 1 : x, x1 = x + 1 < d.nx ? x + 1 : x;
                const uint32_t y0 = y > 0 ? y - 1 : y, y1 = y + 1 < d.ny ? y + 1 : y;
                const uint32_t z0 = z > 0 ? z - 1 : z, z1 = z + 1 < d.nz ? z + 1 : z;
                const float ix = 1.0f / float(x1 - x0), iy = 1.0f / float(y1 - y0), iz = 1.0f / float(z1 - z0);
                const Float3 vx0 = vel(x0, y, z), vx1 = vel(x1, y, z);
                const Float3 vy0 = vel(x, y0, z), vy1 = vel(x, y1, z);
                const Float3 vz0 = vel(x, y, z0), vz1 = vel(x, y, z1);
                const float wx = (vy1.z - vy0.z) * iy - (vz1.y - vz0.y) * iz;
                const float wy = (vz1.x - vz0.x) * iz - (vx1.z - vx0.z) * ix;
                const float wz = (vx1.y - vx0.y) * ix - (vy1.x - vy0.x) * iy;
                const size_t c = d.cell(x, y, z);
                out4[4 * c + 0] = wx;
                out4[4 * c + 1] = wy;
                out4[4 * c + 2] = wz;
                out4[4 * c + 3] = std::sqrt(wx * wx + wy * wy + wz * wz);
            }
        }
    });
}

} // namespace cynfs
