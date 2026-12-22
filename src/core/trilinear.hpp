// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Trilinear interpolation of an array of dims (sx, sy, sz) at grid coordinates (gx, gy, gz)
// (sample i sits at coordinate i), clamped to the array. Mirrors cynfsTrilinear in cynfs.slang.

#pragma once

#include "cynfs/core/grid.hpp"

#include <algorithm>
#include <span>

namespace cynfs {

// The 8 samples to read and their weights.
struct TrilinearCell {
    size_t x0, x1, y0, y1, z0, z1; // offsets: sample = x + y + z
    float tx, ty, tz;

    TrilinearCell(uint32_t sx, uint32_t sy, uint32_t sz, float gx, float gy, float gz) noexcept {
        gx = clampGridCoord(gx, sx);
        gy = clampGridCoord(gy, sy);
        gz = clampGridCoord(gz, sz);
        const uint32_t ix = uint32_t(gx), iy = uint32_t(gy), iz = uint32_t(gz);
        const size_t row = sx, slice = size_t(sx) * size_t(sy);
        x0 = ix;
        x1 = std::min(ix + 1u, sx - 1u);
        y0 = row * iy;
        y1 = row * std::min(iy + 1u, sy - 1u);
        z0 = slice * iz;
        z1 = slice * std::min(iz + 1u, sz - 1u);
        tx = gx - float(ix);
        ty = gy - float(iy);
        tz = gz - float(iz);
    }
};

struct TrilinearCorners {
    float c000, c100, c010, c110, c001, c101, c011, c111;

    TrilinearCorners(std::span<const float> a, const TrilinearCell& c) noexcept
        : c000(a[c.x0 + c.y0 + c.z0]), c100(a[c.x1 + c.y0 + c.z0]), c010(a[c.x0 + c.y1 + c.z0]),
          c110(a[c.x1 + c.y1 + c.z0]), c001(a[c.x0 + c.y0 + c.z1]), c101(a[c.x1 + c.y0 + c.z1]),
          c011(a[c.x0 + c.y1 + c.z1]), c111(a[c.x1 + c.y1 + c.z1]) {}

    [[nodiscard]] float mix(const TrilinearCell& c) const noexcept {
        const auto lerp = [](float a, float b, float t) { return a + (b - a) * t; };
        const float c00 = lerp(c000, c100, c.tx);
        const float c10 = lerp(c010, c110, c.tx);
        const float c01 = lerp(c001, c101, c.tx);
        const float c11 = lerp(c011, c111, c.tx);
        return lerp(lerp(c00, c10, c.ty), lerp(c01, c11, c.ty), c.tz);
    }
    // NaN samples are skipped.
    [[nodiscard]] float min() const noexcept {
        float m = 3.0e38f;
        for (float v : {c000, c100, c010, c110, c001, c101, c011, c111}) m = std::min(m, v);
        return m;
    }
    [[nodiscard]] float max() const noexcept {
        float m = -3.0e38f;
        for (float v : {c000, c100, c010, c110, c001, c101, c011, c111}) m = std::max(m, v);
        return m;
    }
};

inline float trilinear(std::span<const float> a, uint32_t sx, uint32_t sy, uint32_t sz, float gx, float gy,
                       float gz) noexcept {
    const TrilinearCell c(sx, sy, sz, gx, gy, gz);
    return TrilinearCorners(a, c).mix(c);
}

} // namespace cynfs
