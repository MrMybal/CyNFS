// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "cynfs/core/pyramid.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <cmath>

namespace cynfs {

PyramidLayout makePyramidLayout(const GridDims& dims, uint32_t levels) {
    PyramidLayout l;
    l.levels = std::clamp(levels, 1u, kMaxPyramidLevels);
    l.info.resize(l.levels);
    GridDims d = dims;
    uint64_t off = 0;
    for (uint32_t i = 0; i < l.levels; ++i) {
        l.info[i].dims = d;
        l.info[i].offset = off;
        off += d.cellCount();
        d = GridDims{std::max(1u, (d.nx + 1u) / 2u), std::max(1u, (d.ny + 1u) / 2u), std::max(1u, (d.nz + 1u) / 2u)};
    }
    l.totalCells = off;
    return l;
}

float divergenceScale(std::span<const float> div, const ObstacleField& obs) {
    float m = 0.0f;
    for (size_t c = 0; c < div.size(); ++c) {
        if (obs.solidId[c] != 0u) continue;
        if (std::isnan(div[c])) return div[c]; // as the GPU: NaN is above every number
        m = std::max(m, std::fabs(div[c]));
    }
    return m;
}

void buildDivergencePyramid(std::span<const float> div, const ObstacleField& obs, uint32_t levels,
                            DivergencePyramid& out) {
    out.layout = makePyramidLayout(obs.dims, levels);
    out.divergence.assign(out.layout.totalCells, 0.0f);
    out.solid.assign(out.layout.totalCells, 0.0f);
    out.scale = divergenceScale(div, obs);
    const float inv = out.scale > 0.0f ? 1.0f / out.scale : 0.0f;
    const GridDims d0 = obs.dims;
    for (size_t c = 0; c < d0.cellCount(); ++c) {
        const bool solid = obs.solidId[c] != 0u;
        out.divergence[c] = solid ? 0.0f : div[c] * inv;
        out.solid[c] = solid ? 1.0f : 0.0f;
    }
    for (uint32_t l = 1; l < out.layout.levels; ++l) {
        const PyramidLevelInfo& src = out.layout.info[l - 1];
        const PyramidLevelInfo& dst = out.layout.info[l];
        const GridDims sd = src.dims, dd = dst.dims;
        cynnl::parallelFor(dd.nz, [&](uint32_t zb, uint32_t ze, uint32_t) {
            for (uint32_t z = zb; z < ze; ++z) {
                for (uint32_t y = 0; y < dd.ny; ++y) {
                    for (uint32_t x = 0; x < dd.nx; ++x) {
                        float sd0 = 0.0f, ss0 = 0.0f;
                        uint32_t n = 0;
                        for (uint32_t k = 0; k < 8u; ++k) {
                            const uint32_t cx = 2u * x + (k & 1u), cy = 2u * y + ((k >> 1) & 1u), cz = 2u * z + (k >> 2);
                            if (cx >= sd.nx || cy >= sd.ny || cz >= sd.nz) continue;
                            const uint64_t si = src.offset + sd.cell(cx, cy, cz);
                            sd0 += out.divergence[si];
                            ss0 += out.solid[si];
                            ++n;
                        }
                        const uint64_t di = dst.offset + dd.cell(x, y, z);
                        out.divergence[di] = sd0 / float(n);
                        out.solid[di] = ss0 / float(n);
                    }
                }
            }
        }, 1u);
    }
}

float samplePyramidLevel(const PyramidLayout& layout, std::span<const float> data, uint32_t level, float px, float py,
                         float pz) noexcept {
    const PyramidLevelInfo& li = layout.info[level];
    const GridDims d = li.dims;
    return trilinearSample(data.subspan(li.offset, d.cellCount()), d.nx, d.ny, d.nz, px - 0.5f, py - 0.5f, pz - 0.5f);
}

void boundaryProximityFeatures(const GridDims& d, const DomainBoundary& b, uint32_t x, uint32_t y, uint32_t z,
                               float out4[4]) noexcept {
    const float p[3] = {float(x) + 0.5f, float(y) + 0.5f, float(z) + 0.5f};
    const float n[3] = {float(d.nx), float(d.ny), float(d.nz)};
    float dOpen = 1e6f;
    for (uint32_t axis = 0; axis < 3u; ++axis) {
        float dWall = 1e6f;
        const float dNeg = p[axis];
        const float dPos = n[axis] - p[axis];
        if (b.faces[axis * 2u] == BoundaryType::Open) dOpen = std::min(dOpen, dNeg);
        else dWall = std::min(dWall, dNeg);
        if (b.faces[axis * 2u + 1u] == BoundaryType::Open) dOpen = std::min(dOpen, dPos);
        else dWall = std::min(dWall, dPos);
        out4[1 + axis] = dWall / (dWall + 8.0f);
    }
    out4[0] = dOpen / (dOpen + 16.0f);
}

void computeCellFeatures(const DivergencePyramid& pyr, const DomainBoundary& boundary, uint32_t x, uint32_t y,
                         uint32_t z, std::span<float> out) {
    const uint32_t L = pyr.layout.levels;
    static constexpr float kOff[7][3] = {{0, 0, 0}, {-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
    uint32_t k = 0;
    for (uint32_t l = 0; l < L; ++l) {
        const float inv = 1.0f / float(1u << l);
        const float px = (float(x) + 0.5f) * inv, py = (float(y) + 0.5f) * inv, pz = (float(z) + 0.5f) * inv;
        for (uint32_t o = 0; o < 7u; ++o) {
            out[k++] = samplePyramidLevel(pyr.layout, pyr.divergence, l, px + kOff[o][0], py + kOff[o][1], pz + kOff[o][2]);
        }
    }
    for (uint32_t l = 0; l < L; ++l) {
        const float inv = 1.0f / float(1u << l);
        out[k++] = samplePyramidLevel(pyr.layout, pyr.solid, l, (float(x) + 0.5f) * inv, (float(y) + 0.5f) * inv,
                                      (float(z) + 0.5f) * inv);
    }
    float prox[4];
    boundaryProximityFeatures(pyr.layout.info[0].dims, boundary, x, y, z, prox);
    for (float f : prox) out[k++] = f;
}

void computeFeatures(const DivergencePyramid& pyr, const DomainBoundary& boundary, std::span<float> features) {
    const GridDims d = pyr.layout.info[0].dims;
    const uint32_t F = featureCount(pyr.layout.levels);
    cynnl::parallelFor(d.nz, [&](uint32_t zb, uint32_t ze, uint32_t) {
        for (uint32_t z = zb; z < ze; ++z) {
            for (uint32_t y = 0; y < d.ny; ++y) {
                for (uint32_t x = 0; x < d.nx; ++x) {
                    computeCellFeatures(pyr, boundary, x, y, z, features.subspan(size_t(d.cell(x, y, z)) * F, F));
                }
            }
        }
    }, 1u);
}

} // namespace cynfs
